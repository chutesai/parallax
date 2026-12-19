"""Tests for activation sketch generation, quantization, and save/load."""

from __future__ import annotations


import pytest
import torch

from mesh.utils.activation_sketch import (
    ExpertControlSignal,
    ExpertSketch,
    generate_sketches,
    quantize_to_int8,
    save_sketches,
    load_sketches,
)
from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model():
    """Create a TINY model with Mamba stub for CPU testing."""
    config = MeshModelConfig.tiny()
    model = MeshModel(config, use_mamba_stub=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, config


@pytest.fixture
def sample_data(tiny_model):
    """Generate sample input_ids and targets."""
    _, config = tiny_model
    batch_size = 4
    seq_len = 32
    torch.manual_seed(42)
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    return input_ids, targets


# ---------------------------------------------------------------------------
# int8 quantization
# ---------------------------------------------------------------------------


class TestQuantizeInt8:
    def test_roundtrip_preserves_shape(self):
        t = torch.randn(100, 256)
        q, scale = quantize_to_int8(t)
        assert q.shape == t.shape
        assert q.dtype == torch.int8
        assert isinstance(scale, float)

    def test_roundtrip_error_is_small(self):
        t = torch.randn(100, 256)
        q, scale = quantize_to_int8(t)
        recovered = q.float() * scale
        # int8 with 127 levels: max error should be < 1% of max value
        rel_error = (t - recovered).abs().max() / t.abs().max()
        assert rel_error < 0.02  # ~1.5% max relative error

    def test_zero_tensor(self):
        t = torch.zeros(10, 10)
        q, scale = quantize_to_int8(t)
        assert q.abs().sum() == 0
        assert scale == 1.0

    def test_values_in_int8_range(self):
        t = torch.randn(1000) * 100
        q, _ = quantize_to_int8(t)
        assert q.min() >= -127
        assert q.max() <= 127


# ---------------------------------------------------------------------------
# ExpertSketch
# ---------------------------------------------------------------------------


class TestExpertSketch:
    def test_dequantize_inputs(self):
        inputs = torch.randn(50, 256)
        q, scale = quantize_to_int8(inputs)
        sketch = ExpertSketch(
            layer_idx=1,
            expert_idx=3,
            n_tokens=50,
            d_model=256,
            expert_inputs=q,
            expert_inputs_scale=scale,
            output_gradients=q,
            output_gradients_scale=scale,
        )
        recovered = sketch.dequantize_inputs()
        assert recovered.shape == (50, 256)
        assert recovered.dtype == torch.float32

    def test_size_bytes(self):
        n, d = 100, 256
        q = torch.zeros(n, d, dtype=torch.int8)
        sketch = ExpertSketch(
            layer_idx=0,
            expert_idx=0,
            n_tokens=n,
            d_model=d,
            expert_inputs=q,
            expert_inputs_scale=1.0,
            output_gradients=q,
            output_gradients_scale=1.0,
        )
        # 2 int8 tensors of 100*256 = 51200 bytes + 8 for scales
        assert sketch.size_bytes() == 2 * n * d + 8

    def test_to_device(self):
        q = torch.zeros(10, 16, dtype=torch.int8)
        sketch = ExpertSketch(
            layer_idx=0,
            expert_idx=0,
            n_tokens=10,
            d_model=16,
            expert_inputs=q,
            expert_inputs_scale=1.0,
            output_gradients=q,
            output_gradients_scale=1.0,
        )
        moved = sketch.to(torch.device("cpu"))
        assert moved.expert_inputs.device.type == "cpu"

    def test_save_load_roundtrip(self, tmp_path):
        n, d = 50, 64
        inputs = torch.randn(n, d)
        grads = torch.randn(n, d)
        iq, iscale = quantize_to_int8(inputs)
        gq, gscale = quantize_to_int8(grads)

        sketch = ExpertSketch(
            layer_idx=2,
            expert_idx=5,
            n_tokens=n,
            d_model=d,
            expert_inputs=iq,
            expert_inputs_scale=iscale,
            output_gradients=gq,
            output_gradients_scale=gscale,
            routing_weights=torch.rand(n).half(),
        )
        path = tmp_path / "sketch.pt"
        sketch.save(path)
        loaded = ExpertSketch.load(path)

        assert loaded.layer_idx == 2
        assert loaded.expert_idx == 5
        assert loaded.n_tokens == n
        assert loaded.d_model == d
        assert torch.equal(loaded.expert_inputs, iq)
        assert loaded.expert_inputs_scale == iscale
        assert loaded.routing_weights is not None
        assert loaded.routing_weights.shape == (n,)


# ---------------------------------------------------------------------------
# ExpertControlSignal
# ---------------------------------------------------------------------------


class TestExpertControlSignal:
    def test_bytes_roundtrip(self):
        sig = ExpertControlSignal(
            improvement=0.5,
            accept_rate_ema=0.75,
            routing_drift=10,
            sketch_age=3,
            cache_validity=200,
            support_count=512,
            grad_norm=0.01,
            proxy_calibration=200,
            interference_score=50,
            delta_norm_budget=2.0,
        )
        data = sig.to_bytes()
        recovered = ExpertControlSignal.from_bytes(data)
        # float16 has limited precision
        assert abs(recovered.improvement - 0.5) < 0.01
        assert abs(recovered.accept_rate_ema - 0.75) < 0.01
        assert recovered.routing_drift == 10
        assert recovered.sketch_age == 3
        assert recovered.support_count == 512

    def test_json_save_load(self, tmp_path):
        sig = ExpertControlSignal(improvement=0.1, support_count=100)
        path = tmp_path / "control.json"
        sig.save(path)
        loaded = ExpertControlSignal.load(path)
        assert loaded.support_count == 100

    def test_compact_size(self):
        sig = ExpertControlSignal()
        data = sig.to_bytes()
        assert len(data) < 50  # control signals should be tiny


# ---------------------------------------------------------------------------
# generate_sketches (integration with model)
# ---------------------------------------------------------------------------


class TestGenerateSketches:
    def test_produces_sketches_for_all_experts(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)

        # TINY has 4 MoE layers, 8 experts each
        moe_indices = model.get_moe_layer_indices()
        assert len(moe_indices) == 4

        # Should have sketches for experts that received tokens
        assert len(sketches) > 0
        for (li, ei), sketch in sketches.items():
            assert li in moe_indices
            assert 0 <= ei < config.n_routed_experts
            assert sketch.n_tokens > 0
            assert sketch.expert_inputs.dtype == torch.int8
            assert sketch.output_gradients.dtype == torch.int8

    def test_max_tokens_limit(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets, max_tokens_per_expert=16)

        for sketch in sketches.values():
            assert sketch.n_tokens <= 16

    def test_includes_routing_weights_by_default(self, tiny_model, sample_data):
        """Routing weights are mandatory for correct Taylor proxy."""
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)
        for sketch in sketches.values():
            assert sketch.routing_weights is not None
            assert sketch.routing_weights.shape == (sketch.n_tokens,)

    def test_can_exclude_routing_weights(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(
            model,
            input_ids,
            targets,
            include_routing_weights=False,
        )
        for sketch in sketches.values():
            assert sketch.routing_weights is None

    def test_sketch_dimensions_match_model(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)

        for sketch in sketches.values():
            assert sketch.d_model == config.d_model

    def test_gradients_are_nonzero(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)

        for sketch in sketches.values():
            grads = sketch.dequantize_gradients()
            assert grads.abs().sum() > 0, "Output gradients should be nonzero"

    def test_custom_loss_fn(self, tiny_model, sample_data):
        model, config = tiny_model
        input_ids, targets = sample_data

        def custom_loss(logits, tgt):
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)
            )

        sketches = generate_sketches(
            model,
            input_ids,
            targets,
            loss_fn=custom_loss,
        )
        assert len(sketches) > 0


class TestSaveLoadSketches:
    def test_roundtrip(self, tiny_model, sample_data, tmp_path):
        model, _ = tiny_model
        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)

        save_sketches(sketches, tmp_path / "sketches")
        loaded = load_sketches(tmp_path / "sketches")

        assert len(loaded) == len(sketches)
        for key in sketches:
            assert key in loaded
            assert loaded[key].n_tokens == sketches[key].n_tokens
            assert torch.equal(loaded[key].expert_inputs, sketches[key].expert_inputs)


class TestMTPSketches:
    def test_mtp_produces_different_gradients(self, sample_data):
        """MTP loss should produce different output gradients than plain CE."""
        config = MeshModelConfig.tiny_n3()  # has MTP heads
        model = MeshModel(config, use_mamba_stub=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        input_ids, targets = sample_data

        # Plain CE sketches
        torch.manual_seed(123)
        sketches_ce = generate_sketches(model, input_ids, targets, mtp_weight=0.0)

        # MTP sketches
        torch.manual_seed(123)
        sketches_mtp = generate_sketches(model, input_ids, targets, mtp_weight=0.3)

        assert len(sketches_ce) > 0
        assert len(sketches_mtp) > 0

        # At least some gradients should differ
        any_differ = False
        for key in sketches_ce:
            if key in sketches_mtp:
                g_ce = sketches_ce[key].dequantize_gradients()
                g_mtp = sketches_mtp[key].dequantize_gradients()
                if not torch.allclose(g_ce, g_mtp, atol=1e-4):
                    any_differ = True
                    break
        assert any_differ, "MTP gradients should differ from plain CE gradients"


class TestLatentMoESketches:
    def test_latent_sketch_dimensions(self, sample_data):
        """With LatentMoE, sketches should be in latent space."""
        config = MeshModelConfig.tiny_n3()  # latent_dim=128
        model = MeshModel(config, use_mamba_stub=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        input_ids, targets = sample_data
        sketches = generate_sketches(model, input_ids, targets)

        for sketch in sketches.values():
            # LatentMoE: sketch should be in latent_dim, not d_model
            assert sketch.d_model == config.moe_latent_dim
            assert sketch.expert_inputs.shape[1] == config.moe_latent_dim
            assert sketch.output_gradients.shape[1] == config.moe_latent_dim
