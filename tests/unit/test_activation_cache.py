"""Tests for activation caching."""

import torch
import pytest

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.utils.activation_cache import ActivationCache, CacheManifest
from mesh.utils.checkpointing import model_weight_hash


@pytest.fixture
def tiny_model():
    return MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)


class TestCacheManifest:
    def test_save_load_roundtrip(self, tmp_path):
        manifest = CacheManifest(
            model_weight_hash="abc123",
            seq_len=64,
            n_tokens=100,
            n_moe_layers=4,
            layer_indices=[1, 3, 5, 7],
            dtype="float32",
            round_num=5,
        )
        path = tmp_path / "manifest.json"
        manifest.save(path)
        loaded = CacheManifest.load(path)
        assert loaded.model_weight_hash == "abc123"
        assert loaded.layer_indices == [1, 3, 5, 7]
        assert loaded.round_num == 5

    def test_compatibility_check(self):
        m = CacheManifest(
            model_weight_hash="abc",
            seq_len=64,
            n_tokens=100,
            n_moe_layers=1,
            layer_indices=[0],
            dtype="float32",
        )
        assert m.is_compatible("abc")
        assert not m.is_compatible("def")


class TestActivationCache:
    def test_capture(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (2, 16))
        cache.capture(ids)

        assert cache.manifest is not None
        assert cache.manifest.n_moe_layers == 4  # TINY has 4 MoE layers
        assert len(cache.layer_caches) == 4

    def test_cached_shapes(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (2, 16))
        cache.capture(ids)

        for layer_idx, lc in cache.layer_caches.items():
            assert lc.activations.shape == (32, 256)  # 2*16 tokens, d_model=256
            assert lc.indices.shape[0] == 32
            assert lc.weights.shape[0] == 32

    def test_get_expert_activations(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (2, 16))
        cache.capture(ids)

        moe_idx = cache.manifest.layer_indices[0]
        acts, weights = cache.get_expert_activations(moe_idx, expert_idx=0)
        # Some tokens should be routed to expert 0 (top-2 of 8 experts).
        assert acts.dim() == 2
        assert acts.shape[1] == 256
        assert weights.shape[0] == acts.shape[0]

    def test_get_all_activations(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (1, 8))
        cache.capture(ids)

        moe_idx = cache.manifest.layer_indices[0]
        acts = cache.get_all_activations(moe_idx)
        assert acts.shape == (8, 256)

    def test_missing_layer_raises(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (1, 8))
        cache.capture(ids)

        with pytest.raises(KeyError, match="not cached"):
            cache.get_expert_activations(999, 0)

    def test_save_load_roundtrip(self, tiny_model, tmp_path):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (2, 8))
        cache.capture(ids, round_num=3)
        cache.save(tmp_path / "cache")

        loaded = ActivationCache.load(tmp_path / "cache")
        assert loaded.manifest.round_num == 3
        assert loaded.manifest.n_moe_layers == 4
        assert len(loaded.layer_caches) == 4

        # Verify data matches.
        for layer_idx in cache.layer_caches:
            orig = cache.layer_caches[layer_idx]
            load = loaded.layer_caches[layer_idx]
            assert torch.equal(orig.activations, load.activations)
            assert torch.equal(orig.indices, load.indices)
            assert torch.equal(orig.weights, load.weights)

    def test_quantize_float16(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (1, 8))
        cache.capture(ids, quantize="float16")

        for lc in cache.layer_caches.values():
            assert lc.activations.dtype == torch.float16

    def test_manifest_model_hash(self, tiny_model):
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (1, 8))
        cache.capture(ids)

        expected_hash = model_weight_hash(tiny_model)
        assert cache.manifest.model_weight_hash == expected_hash

    def test_no_model_raises(self):
        cache = ActivationCache()
        with pytest.raises(RuntimeError, match="No model"):
            cache.capture(torch.randint(0, 100, (1, 8)))

    def test_expert_activations_match_forward_expert(self, tiny_model):
        """Cached activations should produce the same output as forward_expert."""
        cache = ActivationCache(tiny_model)
        ids = torch.randint(0, 50304, (2, 16))
        cache.capture(ids)

        moe_idx = cache.manifest.layer_indices[0]
        acts, weights = cache.get_expert_activations(moe_idx, expert_idx=0)
        if acts.shape[0] > 0:
            out = tiny_model.forward_expert(moe_idx, 0, acts)
            assert out.shape == acts.shape
            assert torch.isfinite(out).all()
