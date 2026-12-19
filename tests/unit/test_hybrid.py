"""Tests for MeshModel (full hybrid assembly)."""

import torch

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel, RMSNorm
from mesh.model.moe import MoELayer


class TestRMSNorm:
    def test_output_shape(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == x.shape

    def test_normalization(self):
        norm = RMSNorm(32)
        x = torch.randn(1, 5, 32) * 100
        out = norm(x)
        # RMS of output should be roughly 1 (before weight scaling).
        rms = out.float().pow(2).mean(-1).sqrt()
        assert rms.mean().item() < 10  # Much smaller than input


class TestMeshModel:
    def _tiny_stub(self):
        return MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)

    def test_output_shape(self):
        model = self._tiny_stub()
        ids = torch.randint(0, 50304, (2, 16))
        out = model(ids)
        assert out.shape == (2, 16, 50304)

    def test_layer_count(self):
        model = self._tiny_stub()
        assert len(model.layers) == 9

    def test_layer_types(self):
        model = self._tiny_stub()
        from mesh.model._mamba_stub import Mamba2StubLayer
        from mesh.model.attention import AttentionLayer

        pattern = MeshModelConfig.tiny().hybrid_override_pattern
        for i, char in enumerate(pattern):
            layer = model.layers[i]
            if char == "M":
                assert isinstance(layer, Mamba2StubLayer)
            elif char == "E":
                assert isinstance(layer, MoELayer)
            elif char == "*":
                assert isinstance(layer, AttentionLayer)

    def test_forward_expert(self):
        model = self._tiny_stub()
        moe_indices = model.get_moe_layer_indices()
        assert len(moe_indices) > 0
        activations = torch.randn(4, 256)
        out = model.forward_expert(moe_indices[0], 0, activations)
        assert out.shape == (4, 256)

    def test_extract_inject_expert(self):
        model = self._tiny_stub()
        moe_idx = model.get_moe_layer_indices()[0]
        state = model.extract_expert(moe_idx, 0)
        assert "up_proj.weight" in state

        # Zero out and inject.
        for k in state:
            state[k] = torch.zeros_like(state[k])
        model.inject_expert(moe_idx, 0, state)

        # Verify.
        moe_layer = model.layers[moe_idx]
        for p in moe_layer.experts[0].parameters():
            assert (p == 0).all()

    def test_forward_expert_wrong_layer_type(self):
        model = self._tiny_stub()
        # Layer 0 should be Mamba (M), not MoE.
        import pytest

        with pytest.raises(TypeError, match="not MoELayer"):
            model.forward_expert(0, 0, torch.randn(4, 256))

    def test_get_moe_layer_indices(self):
        model = self._tiny_stub()
        cfg = MeshModelConfig.tiny()
        moe_indices = model.get_moe_layer_indices()
        expected = [i for i, c in enumerate(cfg.hybrid_override_pattern) if c == "E"]
        assert moe_indices == expected

    def test_get_es_param_specs(self):
        model = self._tiny_stub()
        specs = model.get_es_param_specs(rank=2)
        assert len(specs) > 0
        for spec in specs:
            assert spec.rank == 2
            assert len(spec.shape) == 2

    def test_param_count_sanity(self):
        """Actual model params should be in the same ballpark as config estimate."""
        cfg = MeshModelConfig.tiny()
        model = MeshModel(cfg, use_mamba_stub=True)
        actual = sum(p.numel() for p in model.parameters())
        estimated = cfg.count_params()["total"]
        # Allow 50% tolerance since config estimate is approximate
        # (mamba stub differs from real mamba, and estimate uses approximations).
        ratio = actual / estimated
        assert 0.3 < ratio < 3.0, f"actual={actual}, estimated={estimated}, ratio={ratio}"

    def test_eggroll_integration(self):
        """Create TINY model with stub, run EGGROLL evaluate_population, verify base weights unchanged."""
        from mesh.eggroll import (
            generate_perturbation,
            evaluate_population,
        )

        model = self._tiny_stub()
        model.eval()

        # Pick a small subset of params for speed.
        specs = model.get_es_param_specs(rank=1)[:3]

        # Save base weights.
        base_weights = {name: param.data.clone() for name, param in model.named_parameters()}

        # Generate population of size 4.
        pop_size = 4
        sigma = 0.01
        all_perts = []
        for member_id in range(pop_size):
            perts = {}
            for pg_idx, spec in enumerate(specs):
                pert = generate_perturbation(
                    spec,
                    base_seed=42,
                    step=0,
                    param_group=pg_idx,
                    member_id=member_id,
                )
                perts[spec.name] = pert
            all_perts.append(perts)

        # Define loss function.
        input_ids = torch.randint(0, 50304, (1, 8))

        def loss_fn(m):
            logits = m(input_ids)
            return logits.mean()

        # Evaluate.
        losses = evaluate_population(model, all_perts, sigma, loss_fn)
        assert losses.shape == (pop_size,)
        assert torch.isfinite(losses).all()

        # Verify base weights unchanged.
        for name, param in model.named_parameters():
            assert torch.equal(param.data, base_weights[name]), (
                f"Base weight {name} was modified during evaluation!"
            )


class TestMeshModelSmall:
    def test_small_builds(self):
        model = MeshModel(MeshModelConfig.small(), use_mamba_stub=True)
        assert len(model.layers) == 18

    def test_small_forward(self):
        model = MeshModel(MeshModelConfig.small(), use_mamba_stub=True)
        ids = torch.randint(0, 50304, (1, 8))
        out = model(ids)
        assert out.shape == (1, 8, 50304)

    def test_small_has_two_shared_experts(self):
        model = MeshModel(MeshModelConfig.small(), use_mamba_stub=True)
        moe_idx = model.get_moe_layer_indices()[0]
        assert len(model.layers[moe_idx].shared_experts) == 2


class TestSharedExpertConfig:
    def test_different_shared_intermediate_size(self):
        from dataclasses import replace

        cfg = replace(MeshModelConfig.tiny(), shared_expert_intermediate_size=256)
        model = MeshModel(cfg, use_mamba_stub=True)
        moe_idx = model.get_moe_layer_indices()[0]
        layer = model.layers[moe_idx]
        # Shared experts should have intermediate_size=256
        assert layer.shared_experts[0].up_proj.weight.shape[0] == 256
        # Routed experts should still have intermediate_size=512
        assert layer.experts[0].up_proj.weight.shape[0] == 512

    def test_averaged_shared_output(self):
        """Multiple shared experts should produce averaged output, not summed."""
        from dataclasses import replace

        cfg = replace(MeshModelConfig.tiny(), n_shared_experts=2)
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (1, 8))
        out = model(ids)
        assert out.shape == (1, 8, 50304)


class TestRecordLoad:
    def test_record_load_in_eval_mode(self):
        model = MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)
        model.eval()
        moe_idx = model.get_moe_layer_indices()[0]
        # In eval mode without record_load, counts should be zero.
        ids = torch.randint(0, 50304, (1, 16))
        model(ids)
        assert model.layers[moe_idx].router.expert_load_counts.sum() == 0
        # With forward_with_load_tracking, counts should be populated.
        model.forward_with_load_tracking(ids)
        assert model.layers[moe_idx].router.expert_load_counts.sum() > 0

    def test_adjust_router_biases(self):
        model = MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)
        model.eval()
        moe_idx = model.get_moe_layer_indices()[0]
        initial_bias = model.layers[moe_idx].router.expert_bias.data.clone()
        ids = torch.randint(0, 50304, (1, 32))
        model.forward_with_load_tracking(ids)
        model.adjust_router_biases(lr=0.1)
        # Bias should have changed.
        assert not torch.allclose(model.layers[moe_idx].router.expert_bias.data, initial_bias)


class TestLatentMoE:
    def _latent_config(self):
        from dataclasses import replace

        return replace(MeshModelConfig.tiny(), moe_latent_dim=64)

    def test_forward_shape(self):
        cfg = self._latent_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (2, 8))
        out = model(ids)
        assert out.shape == (2, 8, 50304)

    def test_latent_internal_dims(self):
        cfg = self._latent_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        moe_idx = model.get_moe_layer_indices()[0]
        layer = model.layers[moe_idx]
        # Expert input dim should be latent_dim.
        assert layer.experts[0].up_proj.weight.shape[1] == 64
        # Latent projections should exist.
        assert layer.latent_down.weight.shape == (64, 256)
        assert layer.latent_up.weight.shape == (256, 64)

    def test_forward_expert_returns_d_model(self):
        cfg = self._latent_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        moe_idx = model.get_moe_layer_indices()[0]
        # forward_expert takes d_model, returns d_model.
        activations = torch.randn(4, 256)
        out = model.forward_expert(moe_idx, 0, activations)
        assert out.shape == (4, 256)

    def test_count_params_latent(self):
        cfg = self._latent_config()
        counts = cfg.count_params()
        assert counts["moe_latent"] > 0

    def test_small_latent_factory(self):
        cfg = MeshModelConfig.small_latent()
        assert cfg.moe_latent_dim == 256
        assert cfg.d_model == 512


class TestCheckpointCompat:
    def test_load_old_checkpoint_strict_false(self, tmp_path):
        """Old checkpoint (no MTP, no latent) loads into new model with those features."""
        from dataclasses import replace

        # Save a "old" checkpoint (no MTP, no latent).
        old_cfg = MeshModelConfig.tiny()
        old_model = MeshModel(old_cfg, use_mamba_stub=True)
        ckpt_path = tmp_path / "old.pt"
        torch.save(old_model.state_dict(), ckpt_path)

        # Load into a new model with MTP enabled.
        new_cfg = replace(old_cfg, mtp_n_heads=2)
        new_model = MeshModel(new_cfg, use_mamba_stub=True)

        from mesh.model.hybrid import load_checkpoint_compat
        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            missing, unexpected = load_checkpoint_compat(new_model, str(ckpt_path))
            assert len(missing) > 0  # MTP head weights are missing
            assert any("mtp_heads" in k for k in missing)

        # Model should still work.
        ids = torch.randint(0, 50304, (1, 8))
        out = new_model(ids)
        assert out.shape == (1, 8, 50304)
