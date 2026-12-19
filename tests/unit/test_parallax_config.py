"""Tests for Parallax-50B model config, Mamba-3, Block AttnRes, and QK-Clip."""

from dataclasses import replace

import pytest
import torch

from mesh.model.config import MeshModelConfig, get_config



# NOTE (2026-08-23 test burn-down): the relu2/k24/wide256 sibling presets and
# the entire parallax_prod_candidate_* scaling-exploration catalog were culled
# from get_config() when production settled on parallax_trackh_7b8_1b_gemmsat.
# The tests that pinned their geometry (13 cases) described deleted configs
# and are removed with them; the surviving presets keep their pins below.

class TestParallax50bPattern:
    """Verify the hybrid_override_pattern produces expected sublayer counts."""

    def test_pattern_sublayer_counts(self):
        cfg = MeshModelConfig.parallax_50b()
        assert cfg.n_mamba_layers == 28, f"Expected 28 Mamba, got {cfg.n_mamba_layers}"
        assert cfg.n_attention_layers == 4, f"Expected 4 Attention, got {cfg.n_attention_layers}"
        assert cfg.n_moe_layers == 32, f"Expected 32 MoE, got {cfg.n_moe_layers}"
        assert cfg.n_layers == 64, f"Expected 64 total sublayers, got {cfg.n_layers}"

    def test_pattern_structure(self):
        """Verify the repeating unit and trailing."""
        cfg = MeshModelConfig.parallax_50b()
        pattern = cfg.hybrid_override_pattern
        # 4 cycles of 7×(ME) + *E = 64 sublayers.
        # 7:1 Mamba:Attention ratio, every layer paired with MoE.
        assert pattern == ("ME" * 7 + "*E") * 4
        assert len(pattern) == 64

    def test_pattern_only_valid_chars(self):
        cfg = MeshModelConfig.parallax_50b()
        valid = set("ME*")
        assert set(cfg.hybrid_override_pattern).issubset(valid)


class TestParallax50bConfig:
    """Verify all config field values."""

    def test_config_values(self):
        cfg = MeshModelConfig.parallax_50b()
        assert cfg.d_model == 4096
        assert cfg.vocab_size == 128256
        assert cfg.d_state == 64
        assert cfg.expand == 2
        assert cfg.headdim == 64  # 64 (not 128) to fit MIMO bwd_bwd kernel in L40S/Ada shared mem
        assert cfg.n_q_heads == 32
        assert cfg.n_kv_heads == 8
        assert cfg.head_dim == 128
        assert cfg.max_seq_len == 4096
        assert cfg.rope_theta == 1_000_000.0
        assert cfg.n_routed_experts == 768
        assert cfg.num_experts_per_tok == 16
        assert cfg.moe_intermediate_size == 896
        assert cfg.n_shared_experts == 0
        assert cfg.moe_latent_dim == 1024
        assert cfg.expert_ternary is True
        assert cfg.routed_scaling_factor == 1.0
        assert cfg.tie_word_embeddings is False
        # Mamba-3 fields
        assert cfg.use_mamba3 is True
        assert cfg.mamba3_mimo is True
        assert cfg.mamba3_mimo_rank == 2
        assert cfg.mamba3_chunk_size == 16
        # Block AttnRes
        assert cfg.use_block_attn_res is True
        # Shared-weight MTP
        assert cfg.mtp_n_heads == 2
        assert cfg.mtp_shared_weights is True

    def test_get_config_registry(self):
        cfg = get_config("parallax_50b")
        assert cfg.d_model == 4096
        assert cfg.n_routed_experts == 768

    def test_count_params(self):
        cfg = MeshModelConfig.parallax_50b()
        counts = cfg.count_params()
        # Sanity: total should be in the ~50B range
        total = counts["total"]
        assert total > 30_000_000_000, f"Total params {total} seems too low"
        assert total < 100_000_000_000, f"Total params {total} seems too high"
        # Active should be ~9B
        active = counts["active"]
        assert active > 5_000_000_000, f"Active params {active} seems too low"
        assert active < 15_000_000_000, f"Active params {active} seems too high"


class TestParallax50bInstantiation:
    """Test model instantiation with a scaled-down version."""

    def test_instantiation_tiny_pattern(self):
        """Build a tiny model with the parallax pattern + Mamba3 stub + Block AttnRes."""
        from mesh.model.hybrid import MeshModel

        # Use parallax pattern but with tiny dimensions
        pattern = "MMMEMM*E" * 2 + "MM"  # 2 cycles + trailing = 18 sublayers
        cfg = MeshModelConfig(
            d_model=64,
            vocab_size=256,
            hybrid_override_pattern=pattern,
            d_state=16,
            expand=2,
            headdim=16,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_seq_len=128,
            rope_theta=1_000_000.0,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            n_shared_experts=0,
            moe_latent_dim=32,
            expert_ternary=False,
            use_mamba3=True,
            use_block_attn_res=True,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.layers) == 18

        # Verify forward pass works
        x = torch.randint(0, 256, (1, 16))
        logits = model(x)
        assert logits.shape == (1, 16, 256)


class TestParallaxPro6000Config:
    """Verify the Pro 6000 8k local-learner target shape."""

    def test_config_values(self):
        cfg = MeshModelConfig.parallax_pro6000_41b()
        assert cfg.d_model == 3072
        assert cfg.max_seq_len == 8192
        assert cfg.headdim == 128
        assert cfg.n_q_heads == 24
        assert cfg.n_kv_heads == 8
        assert cfg.head_dim == 128
        assert cfg.n_routed_experts == 768
        assert cfg.num_experts_per_tok == 24
        assert cfg.moe_intermediate_size == 768
        assert cfg.moe_latent_dim == 1024
        assert cfg.n_mamba_layers == 28
        assert cfg.n_attention_layers == 4
        assert cfg.n_moe_layers == 32
        assert cfg.use_mamba3 is True
        assert cfg.mamba3_mimo is True
        assert cfg.mamba3_mimo_rank == 2
        assert cfg.mamba3_chunk_size == 16
        assert cfg.mtp_n_heads == 2

    def test_get_config_registry(self):
        cfg = get_config("parallax_pro6000_41b")
        assert cfg.d_model == 3072
        assert cfg.headdim == 128

    def test_native_fp4_large_config_registry(self):
        cfg = get_config("parallax_pro6000_80b")
        assert cfg.d_model == 3072
        assert cfg.moe_intermediate_size == 1536
        assert cfg.moe_intermediate_size % 128 == 0

    def test_mixed_mamba_registry(self):
        cfg = get_config("parallax_pro6000_105b_mixed_mamba")
        assert cfg.d_model == 3072
        assert cfg.moe_intermediate_size == 2048
        assert cfg.n_mamba_layers == 28
        assert cfg.resolved_mamba3_mimo_pattern == "SSSSSSSSSMSSMSSSMSSMSSMSMSMS"
        assert cfg.resolved_mamba3_mimo_pattern.count("M") == 7
        assert cfg.resolved_mamba3_mimo_pattern.count("S") == 21
        assert cfg.mamba3_is_mimo_layer(0) is False
        assert cfg.mamba3_is_mimo_layer(9) is True
        assert cfg.mamba3_chunk_size_for_layer(0) == 64
        assert cfg.mamba3_chunk_size_for_layer(9) == 16

    def test_mamba2_mimo_registry(self):
        cfg = get_config("parallax_pro6000_105b_mamba2_mimo")
        assert cfg.d_model == 3072
        assert cfg.moe_intermediate_size == 2048
        assert cfg.n_mamba_layers == 28
        assert cfg.resolved_mamba3_mimo_pattern == "222222222M22M222M22M22M2M2M2"
        assert cfg.resolved_mamba3_mimo_pattern.count("M") == 7
        assert cfg.resolved_mamba3_mimo_pattern.count("2") == 21
        assert cfg.mamba_layer_mode(0) == "2"
        assert cfg.mamba_layer_mode(9) == "M"
        assert cfg.mamba3_is_mimo_layer(0) is False
        assert cfg.mamba3_is_mimo_layer(9) is True

    def test_all_mamba2_registry(self):
        for name, expected_intermediate in [
            ("parallax_pro6000_41b_mamba2", 768),
            ("parallax_pro6000_80b_mamba2", 1536),
            ("parallax_pro6000_105b_mamba2", 2048),
        ]:
            cfg = get_config(name)
            assert cfg.d_model == 3072
            assert cfg.moe_intermediate_size == expected_intermediate
            assert cfg.n_mamba_layers == 28
            assert cfg.use_mamba3 is False
            assert cfg.mamba3_mimo is False
            assert cfg.resolved_mamba3_mimo_pattern == "2" * 28
            assert cfg.resolved_mamba3_mimo_pattern.count("M") == 0
            assert cfg.resolved_mamba3_mimo_pattern.count("2") == 28
            assert cfg.mamba_layer_mode(0) == "2"
            assert cfg.mamba_layer_mode(27) == "2"
            assert cfg.mamba3_is_mimo_layer(0) is False

    def test_invalid_mixed_mamba_pattern_rejected(self):
        cfg = MeshModelConfig.parallax_pro6000_80b()
        cfg = replace(cfg, mamba3_mimo_pattern="SM")
        try:
            _ = cfg.resolved_mamba3_mimo_pattern
        except ValueError as exc:
            assert "must match" in str(exc)
        else:
            raise AssertionError("short mamba3_mimo_pattern should fail")

    def test_count_params(self):
        counts = MeshModelConfig.parallax_pro6000_41b().count_params()
        assert 40_000_000_000 < counts["total"] < 43_000_000_000
        assert 3_800_000_000 < counts["active"] < 4_200_000_000

    def test_native_fp4_large_count_params(self):
        counts = MeshModelConfig.parallax_pro6000_80b().count_params()
        assert 79_000_000_000 < counts["total"] < 82_000_000_000
        assert 5_100_000_000 < counts["active"] < 5_700_000_000


class TestParallaxProdSmall10bConfig:
    def test_geometry_and_registry(self):
        cfg = get_config("parallax_prod_small_10b")

        assert cfg.d_model == 1536
        assert cfg.n_gdn2_layers == 18
        assert cfg.n_sliding_attention_layers == 8
        assert cfg.n_global_attention_layers == 6
        assert cfg.n_moe_layers == 32
        assert cfg.gdn2_n_heads == 12
        assert cfg.gdn2_head_dim == 128
        assert cfg.gdn2_n_heads * cfg.gdn2_head_dim == cfg.d_model
        assert cfg.n_q_heads == 24
        assert cfg.n_kv_heads == 6
        assert cfg.n_q_heads // cfg.n_kv_heads == 4
        assert cfg.head_dim == 64
        assert cfg.n_routed_experts == 256
        assert cfg.num_experts_per_tok == 16
        assert cfg.moe_latent_dim == 512
        assert cfg.moe_intermediate_size == 768
        assert cfg.expert_activation == "swiglu"
        assert cfg.global_attention_type == "msa"

    def test_parameter_budget(self):
        counts = MeshModelConfig.parallax_prod_small_10b().count_params()

        # historical budget + final_norm (1,536) + block_attn_res (65 x 2 x 1,536 = 199,680)
        # + 18 * 1,548 fast-GDN2 correction (wrapper pre-norm 1,536, g_proj bias
        # 1,536, A_log is 12 heads rather than key_dim 1,536)
        assert counts["final_norm"] == 1_536 and counts["block_attn_res"] == 199_680
        assert counts["head_scalar"] == 0 and counts["lm_head"] == counts["embed"]
        assert counts["total"] == 10_517_521_664 + 201_216 + 27_864 == 10_517_750_744
        assert counts["active"] == 1_457_825_024 + 201_216 + 27_864 == 1_458_054_104
        assert counts["moe_routed"] == 9_663_676_416

class TestParallaxTrackH5b1bConfig:
    def test_geometry_and_parameter_budget(self):
        cfg = get_config("parallax_trackh_5b_1b")
        counts = cfg.count_params()

        assert cfg.d_model == 1152
        assert cfg.n_q_heads == 16
        assert cfg.n_kv_heads == 4
        assert cfg.n_q_heads // cfg.n_kv_heads == 4
        assert cfg.gdn2_n_heads == 9
        assert cfg.gdn2_head_dim == 128
        assert cfg.gdn2_n_heads * cfg.gdn2_head_dim == cfg.d_model
        assert cfg.n_routed_experts == 160
        assert cfg.num_experts_per_tok == 16
        assert cfg.moe_latent_dim == 384
        assert cfg.moe_intermediate_size == 1152
        assert cfg.expert_activation == "relu2"
        # historical budget + final_norm (1,152) + block_attn_res (65 x 2 x 1,152 = 149,760)
        # + 18 * 1,161 fast-GDN2 correction (wrapper pre-norm 1,152, g_proj bias
        # 1,152, A_log is 9 heads rather than key_dim 1,152)
        assert counts["final_norm"] == 1_152 and counts["block_attn_res"] == 149_760
        assert counts["head_scalar"] == 0 and counts["lm_head"] == counts["embed"]
        assert counts["total"] == 5_078_219_264 + 150_912 + 20_898 == 5_078_391_074
        assert counts["active"] == 1_001_355_776 + 150_912 + 20_898 == 1_001_527_586
        assert counts["moe_routed"] == 4_529_848_320


class TestParallaxProdOwnerCV106bConfig:
    def test_track_h_geometry_and_parameter_budget(self):
        cfg = get_config("parallax_prod_owner_cv_106b")
        counts = cfg.count_params()

        assert cfg.d_model == 3072
        assert cfg.n_moe_layers == 32
        assert cfg.n_routed_experts == 1024
        assert cfg.num_experts_per_tok == 32
        assert cfg.moe_latent_dim == 1024
        assert cfg.moe_intermediate_size == 1024
        assert cfg.expert_activation == "swiglu"
        assert cfg.gdn2_n_heads * cfg.gdn2_head_dim == cfg.d_model
        assert counts["moe_routed"] == 103_079_215_104
        # historical budget + final_norm (3,072) + block_attn_res (65 x 2 x 3,072 = 399,360)
        # + 18 * 3,096 fast-GDN2 correction (wrapper pre-norm 3,072, g_proj bias
        # 3,072, A_log is 24 heads rather than key_dim 3,072)
        assert counts["final_norm"] == 3_072 and counts["block_attn_res"] == 399_360
        assert counts["head_scalar"] == 0 and counts["lm_head"] == counts["embed"]
        assert counts["total"] == 105_726_312_704 + 402_432 + 55_728 == 105_726_770_864
        assert counts["active"] == 5_868_323_072 + 402_432 + 55_728 == 5_868_781_232


class TestMamba3Stub:
    """Verify Mamba-3 stub layer interface."""

    def test_mamba3_stub_forward_shape(self):
        from mesh.model._mamba3_stub import Mamba3StubLayer

        layer = Mamba3StubLayer(d_model=64, d_state=16, expand=2, headdim=16)
        x = torch.randn(2, 8, 64)
        out = layer(x)
        assert out.shape == (2, 8, 64)

    def test_mamba3_stub_residual(self):
        """Stub should apply residual connection."""
        from mesh.model._mamba3_stub import Mamba3StubLayer

        layer = Mamba3StubLayer(d_model=32)
        x = torch.randn(1, 4, 32)
        out = layer(x)
        # Output should differ from input (residual + linear transform)
        assert not torch.allclose(out, x)

    def test_mamba3_stub_mimo_params_accepted(self):
        """MIMO params should be accepted without error (ignored in stub)."""
        from mesh.model._mamba3_stub import Mamba3StubLayer

        layer = Mamba3StubLayer(
            d_model=64, is_mimo=True, mimo_rank=4, rope_fraction=0.5, chunk_size=16
        )
        x = torch.randn(1, 4, 64)
        out = layer(x)
        assert out.shape == (1, 4, 64)


class TestBlockAttnRes:
    """Verify Block Attention Residual aggregation."""

    def test_zero_init_uniform_weights(self):
        """Zero-initialized proj should produce uniform softmax weights."""
        from mesh.model.block_attn_res import BlockAttnRes

        bar = BlockAttnRes(d_model=32)
        assert torch.all(bar.proj.weight == 0)

        # With zero weights, softmax should produce uniform distribution
        blocks = [torch.randn(1, 4, 32), torch.randn(1, 4, 32)]
        partial = torch.randn(1, 4, 32)
        out = bar(blocks, partial)
        # Uniform weights → output = mean of all inputs
        expected = torch.stack(blocks + [partial]).mean(dim=0)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_first_layer_in_block_can_exclude_partial(self):
        """First layer in a block should attend only to completed blocks."""
        from mesh.model.block_attn_res import BlockAttnRes

        bar = BlockAttnRes(d_model=16)
        blocks = [torch.randn(1, 3, 16), torch.randn(1, 3, 16)]
        out = bar(blocks)
        expected = torch.stack(blocks).mean(dim=0)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_aggregation_output_shape(self):
        """Output shape should match input shape [B, T, D]."""
        from mesh.model.block_attn_res import BlockAttnRes

        bar = BlockAttnRes(d_model=64)
        blocks = [torch.randn(2, 8, 64) for _ in range(3)]
        partial = torch.randn(2, 8, 64)
        out = bar(blocks, partial)
        assert out.shape == (2, 8, 64)

    def test_batched_two_phase_matches_naive_attnres(self):
        """Batched inter-block phase must equal independent BAR calls."""
        from mesh.model.block_attn_res import BlockAttnRes

        modules = torch.nn.ModuleList([BlockAttnRes(d_model=12) for _ in range(3)])
        for idx, module in enumerate(modules):
            with torch.no_grad():
                module.proj.weight.normal_(mean=0.0, std=0.2 + idx * 0.05)
                module.norm.weight.uniform_(0.8, 1.2)

        blocks = [torch.randn(2, 5, 12) for _ in range(4)]
        partial = torch.randn(2, 5, 12)
        inter_weighted, inter_max, inter_denom = BlockAttnRes.batched_inter_stats(modules, blocks)

        for idx, module in enumerate(modules):
            first_layer = module.stats_to_output(inter_weighted[idx], inter_denom[idx])
            with_partial = module.merge_inter_stats_with_partial(
                inter_weighted[idx],
                inter_max[idx],
                inter_denom[idx],
                partial,
            )
            torch.testing.assert_close(first_layer, module(blocks), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(with_partial, module(blocks, partial), atol=1e-5, rtol=1e-5)

    def test_block_attn_res_model_forward(self):
        """Tiny model with Block AttnRes produces correct output shape."""
        from mesh.model.hybrid import MeshModel

        pattern = "ME*E"  # 1 attention boundary
        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern=pattern,
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            use_block_attn_res=True,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.block_attn_res) == len(pattern)
        assert model.block_attn_res_head is not None

        x = torch.randint(0, 128, (1, 8))
        logits = model(x)
        assert logits.shape == (1, 8, 128)

    def test_block_attn_res_uses_paper_delta_recurrence(self):
        """BAR should accumulate layer deltas, not residualized hidden states."""
        from mesh.model.hybrid import MeshModel

        class AddDelta(torch.nn.Module):
            def __init__(self, delta: torch.Tensor) -> None:
                super().__init__()
                self.register_buffer("delta", delta)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.delta

        cfg = MeshModelConfig(
            d_model=8,
            vocab_size=64,
            hybrid_override_pattern="DDDD",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=4,
            max_seq_len=16,
            n_routed_experts=1,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            use_block_attn_res=True,
            block_attn_res_block_size=2,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        deltas = [torch.full((1, 2, 8), float(i + 1)) for i in range(4)]
        model.layers = torch.nn.ModuleList([AddDelta(delta) for delta in deltas])

        x = torch.randn(1, 2, 8)
        out = model._forward_block_attn_res(x)

        # Zero pseudo-query means each AttnRes call is a uniform average.  The
        # expected final output is mean([embedding, delta1+delta2, delta3+delta4]).
        expected = torch.stack([x, deltas[0] + deltas[1], deltas[2] + deltas[3]]).mean(dim=0)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_no_block_attn_res_when_disabled(self):
        """Block AttnRes should not be created when disabled."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="ME*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            use_block_attn_res=False,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.block_attn_res) == 0


class TestAdaptiveLoops:
    """Verify fixed-depth adaptive loop scaffolding."""

    def test_resolved_adaptive_loop_layers_selects_upper_eligible_layers(self):
        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="RERWERE",
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=16,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            adaptive_loop_count=2,
            adaptive_loop_after="R",
            adaptive_loop_depth=3,
        )
        assert cfg.resolved_adaptive_loop_layers() == {2: 3, 5: 3}
        counts = cfg.count_params()
        assert counts["active_loop_compute_equiv"] > counts["active"]
        assert counts["total"] == replace(cfg, adaptive_loop_count=0).count_params()["total"]

    def test_adaptive_loop_forward_shape(self):
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="RERE",
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=16,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            adaptive_loop_count=1,
            adaptive_loop_after="R",
            adaptive_loop_depth=2,
        )
        model = MeshModel(cfg)
        assert model._adaptive_loop_layers == {2: 2}
        ids = torch.randint(0, 128, (1, 8))
        logits = model(ids)
        assert logits.shape == (1, 8, 128)

    def test_resolved_adaptive_loop_blocks_require_contiguous_positions(self):
        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="RDRD",
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=16,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            adaptive_loop_block_positions="0,1,2",
            adaptive_loop_block_depth=4,
        )
        assert cfg.resolved_adaptive_loop_blocks() == [((0, 1, 2), 4)]
        counts = cfg.count_params()
        assert counts["active_loop_compute_equiv"] > counts["active"]
        assert (
            counts["total"]
            == replace(
                cfg,
                adaptive_loop_block_positions=None,
                adaptive_loop_block_depth=1,
            ).count_params()["total"]
        )

    def test_adaptive_loop_block_forward_shape(self):
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="RDRD",
            n_q_heads=2,
            n_kv_heads=1,
            head_dim=16,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            adaptive_loop_block_positions="0,1",
            adaptive_loop_block_depth=3,
        )
        model = MeshModel(cfg)
        assert model._adaptive_loop_blocks == [((0, 1), 3)]
        ids = torch.randint(0, 128, (1, 8))
        logits = model(ids)
        assert logits.shape == (1, 8, 128)


class TestQKClip:
    """Verify QK-Clip attention weight rescaling."""

    def _make_model_with_large_qk(self):
        """Create a tiny model and inflate Q/K weights to exceed tau."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        # Inflate Q/K weights to make s_max > tau
        attn = model.layers[0]
        with torch.no_grad():
            attn.q_proj.weight.mul_(50.0)
            attn.k_proj.weight.mul_(50.0)
        return model

    def test_qk_clip_rescales(self):
        """Verify clipping occurs when s_max exceeds tau."""
        from mesh.model.attention import qk_clip

        model = self._make_model_with_large_qk()
        attn = model.layers[0]
        q_norm_before = attn.q_proj.weight.norm().item()

        n_clipped = qk_clip(model, tau=10.0)
        assert n_clipped > 0, "Expected some heads to be clipped"

        q_norm_after = attn.q_proj.weight.norm().item()
        assert q_norm_after < q_norm_before, "Q weights should be reduced after clipping"

    def test_qk_clip_gqa_all_q_heads(self):
        """Verify QK-Clip checks all Q heads via per-KV-group clipping."""
        from mesh.model.attention import qk_clip

        model = self._make_model_with_large_qk()
        attn = model.layers[0]
        # Model has n_q_heads=4, n_kv_heads=2 → 2 groups of 2 Q heads each
        # Very low tau ensures all groups clip → all 4 Q heads counted
        n_clipped = qk_clip(model, tau=1.0)
        assert n_clipped == attn.n_q_heads, f"Expected {attn.n_q_heads} clipped, got {n_clipped}"

    def test_qk_clip_no_over_shrink(self):
        """Verify shared K heads aren't over-shrunk by per-group clipping."""
        from mesh.model.attention import qk_clip

        model = self._make_model_with_large_qk()
        attn = model.layers[0]
        attn.k_proj.weight.view(2, 8, -1)[0].norm().item()
        qk_clip(model, tau=10.0)
        k_norm_after = attn.k_proj.weight.view(2, 8, -1)[0].norm().item()
        # Run a second clip — should be a no-op if first clip was sufficient
        qk_clip(model, tau=10.0)
        k_norm_after2 = attn.k_proj.weight.view(2, 8, -1)[0].norm().item()
        assert abs(k_norm_after - k_norm_after2) < 1e-5, (
            "Second clip shouldn't further shrink K heads"
        )

    def test_qk_clip_noop(self):
        """Verify no clipping when weights are small."""
        from mesh.model.attention import qk_clip
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        # Default init should have small weights
        n_clipped = qk_clip(model, tau=1000.0)
        assert n_clipped == 0, f"Expected 0 clips but got {n_clipped}"

    def test_activation_bound_q_only_clips_gqa_heads_and_preserves_shared_k(self):
        from mesh.model.attention import apply_qk_clip, configure_qk_clip_collection

        model = self._make_model_with_large_qk()
        attention = model.layers[0]
        assert configure_qk_clip_collection(model, enabled=True) == 1
        model.train()
        model(torch.randint(0, 128, (2, 16)))
        q_before = attention.q_proj.weight.detach().clone()
        k_before = attention.k_proj.weight.detach().clone()

        metrics = apply_qk_clip(
            model,
            tau=1.0,
            source="activation_bound",
            gqa_mode="q_only",
        )

        assert metrics["qk_clip_heads"] == attention.n_q_heads
        assert metrics["qk_activation_bound_max"] > 1.0
        assert metrics["qk_same_token_logit_max"] <= metrics["qk_activation_bound_max"]
        assert not torch.equal(attention.q_proj.weight, q_before)
        torch.testing.assert_close(attention.k_proj.weight, k_before, rtol=0, atol=0)

        reset_metrics = apply_qk_clip(
            model,
            tau=1.0,
            source="activation_bound",
            gqa_mode="q_only",
        )
        assert reset_metrics["qk_clip_missing_layers"] == 1
        assert reset_metrics["qk_clip_heads"] == 0

    def test_qk_clip_finds_msa_main_qk_projections(self):
        from mesh.model.attention import MSAAttentionLayer, qk_clip

        layer = MSAAttentionLayer(
            d_model=128,
            n_q_heads=1,
            n_kv_heads=1,
            head_dim=128,
            max_seq_len=128,
            sparse_topk=4,
            index_loss_weight=0.0,
        )
        model = torch.nn.Sequential(layer)
        with torch.no_grad():
            layer.q_proj.weight.mul_(50.0)
            layer.k_proj.weight.mul_(50.0)
        assert qk_clip(model, tau=1.0) == 1


class TestRopeThetaPropagation:
    """Verify rope_theta flows from config through to RoPE."""

    def test_default_rope_theta(self):
        cfg = MeshModelConfig.tiny()
        assert cfg.rope_theta == 10000.0

    def test_custom_rope_theta(self):
        cfg = MeshModelConfig.parallax_50b()
        assert cfg.rope_theta == 1_000_000.0

    def test_rope_theta_reaches_rope(self):
        """Verify rope_theta propagates to AttentionLayer's RoPE module."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=64,
            vocab_size=256,
            hybrid_override_pattern="*E",
            d_state=16,
            expand=2,
            headdim=16,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_seq_len=128,
            rope_theta=500_000.0,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            n_shared_experts=0,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        # The first layer should be attention (*)
        attn_layer = model.layers[0]
        # RoPE inv_freq should reflect base=500000
        inv_freq = attn_layer.rope.inv_freq
        # First element of inv_freq = 1 / (base^(0/head_dim)) = 1.0
        assert torch.isclose(inv_freq[0], torch.tensor(1.0)), (
            f"inv_freq[0] = {inv_freq[0]}, expected 1.0"
        )
        # Second element = 1 / (base^(2/16)) = 1 / (500000^0.125)
        expected = 1.0 / (500_000.0 ** (2.0 / 16.0))
        assert torch.isclose(inv_freq[1], torch.tensor(expected), rtol=1e-4), (
            f"inv_freq[1] = {inv_freq[1]}, expected {expected}"
        )

    def test_backward_compat_existing_configs(self):
        """Existing configs should use default rope_theta=10000.0."""
        for name in ["tiny", "small", "medium", "large_ternary_n3_20b"]:
            cfg = get_config(name)
            assert cfg.rope_theta == 10000.0, (
                f"{name} has rope_theta={cfg.rope_theta}, expected 10000.0"
            )


class TestSharedWeightMTP:
    """Verify shared-weight MTP (GLM-5/Nemotron style)."""

    def test_shared_weights_single_module(self):
        """With mtp_shared_weights=True, only 1 MTPHead module should exist."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.mtp_heads) == 1, "Shared MTP should have 1 module"
        assert model._mtp_n_depths == 2, "Should predict 2 depths"

    def test_shared_mtp_forward_produces_n_logits(self):
        """forward_with_mtp should produce N logit tensors even with shared weights."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 128, (1, 8))
        main_logits, mtp_logits = model.forward_with_mtp(ids)
        assert main_logits.shape == (1, 8, 128)
        assert len(mtp_logits) == 2
        for ml in mtp_logits:
            assert ml.shape == (1, 8, 128)

    def test_shared_mtp_loss_gradient(self):
        """Gradient should flow through shared MTP head at both depths."""
        from mesh.model.hybrid import MeshModel
        from mesh.model.mtp import mtp_loss

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 128, (2, 16))
        targets = torch.randint(0, 128, (2, 16))
        main_logits, mtp_logits = model.forward_with_mtp(ids)
        loss = mtp_loss(main_logits, mtp_logits, targets, mtp_weight=0.3)
        loss.backward()
        # Shared head's proj should have gradient
        shared_head = model.mtp_heads[0]
        assert shared_head.proj.weight.grad is not None
        assert shared_head.proj.weight.grad.abs().sum() > 0

    def test_shared_vs_independent_param_count(self):
        """Shared weights should have fewer params than independent."""
        d = 32
        shared_cfg = MeshModelConfig(
            d_model=d,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=True,
        )
        indep_cfg = MeshModelConfig(
            d_model=d,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=False,
        )
        shared_mtp = shared_cfg.count_params()["mtp"]
        indep_mtp = indep_cfg.count_params()["mtp"]
        expected_per_head = d + 2 * d * d
        assert shared_mtp == expected_per_head  # 1 head
        assert indep_mtp == 2 * expected_per_head  # 2 heads
        assert shared_mtp < indep_mtp

    def test_independent_mtp_still_works(self):
        """mtp_shared_weights=False should create N separate heads."""
        from mesh.model.hybrid import MeshModel

        cfg = MeshModelConfig(
            d_model=32,
            vocab_size=128,
            hybrid_override_pattern="M*E",
            d_state=8,
            expand=2,
            headdim=8,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=8,
            max_seq_len=64,
            n_routed_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            n_shared_experts=0,
            mtp_n_heads=2,
            mtp_shared_weights=False,
        )
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.mtp_heads) == 2
        # Heads should be distinct modules
        assert model.mtp_heads[0] is not model.mtp_heads[1]
        ids = torch.randint(0, 128, (1, 8))
        main_logits, mtp_logits = model.forward_with_mtp(ids)
        assert len(mtp_logits) == 2
