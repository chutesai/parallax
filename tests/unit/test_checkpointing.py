"""Tests for checkpointing utilities."""

import torch
import pytest

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.eggroll import EggrollOptimizer, ESConfig
from mesh.utils.checkpointing import (
    model_weight_hash,
    save_checkpoint,
    load_checkpoint,
    save_version_log,
    load_version_log,
    extract_expert_weights,
)


@pytest.fixture
def tiny_model():
    return MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)


@pytest.fixture
def optimizer(tiny_model):
    specs = tiny_model.get_es_param_specs(rank=1)[:3]  # small subset for speed
    config = ESConfig(population_size=4, sigma=0.02)
    return EggrollOptimizer(tiny_model, specs, config, base_seed=42)


class TestModelWeightHash:
    def test_deterministic(self, tiny_model):
        h1 = model_weight_hash(tiny_model)
        h2 = model_weight_hash(tiny_model)
        assert h1 == h2

    def test_changes_after_modification(self, tiny_model):
        h1 = model_weight_hash(tiny_model)
        # Modify a parameter.
        with torch.no_grad():
            tiny_model.embed.weight[0, 0] += 1.0
        h2 = model_weight_hash(tiny_model)
        assert h1 != h2

    def test_is_hex_string(self, tiny_model):
        h = model_weight_hash(tiny_model)
        assert len(h) == 16
        int(h, 16)  # should not raise


class TestCheckpoint:
    def test_save_load_roundtrip(self, tiny_model, optimizer, tmp_path):
        # Run one step to populate optimizer state.
        ids = torch.randint(0, 50304, (1, 8))
        optimizer.step(0, lambda m: m(ids).mean())

        path = tmp_path / "ckpt.pt"
        weight_hash = save_checkpoint(path, tiny_model, optimizer, round_num=1)

        assert path.exists()
        assert isinstance(weight_hash, str)

        # Create fresh model/optimizer and load.
        model2 = MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)
        specs = model2.get_es_param_specs(rank=1)[:3]
        opt2 = EggrollOptimizer(model2, specs, ESConfig(population_size=4), base_seed=42)

        info = load_checkpoint(path, model2, opt2)
        assert info["round_num"] == 1
        assert info["weight_hash"] == weight_hash

        # Verify model weights match.
        for (n1, p1), (n2, p2) in zip(tiny_model.named_parameters(), model2.named_parameters()):
            assert torch.equal(p1, p2), f"Mismatch in {n1}"

    def test_extra_metadata(self, tiny_model, optimizer, tmp_path):
        path = tmp_path / "ckpt.pt"
        save_checkpoint(
            path,
            tiny_model,
            optimizer,
            round_num=0,
            extra={"loss": 2.5, "note": "test"},
        )
        info = load_checkpoint(path, tiny_model, optimizer)
        assert info["extra"]["loss"] == 2.5
        assert info["extra"]["note"] == "test"


class TestVersionLog:
    def test_append_and_load(self, tmp_path):
        log_path = tmp_path / "versions.json"
        save_version_log(log_path, round_num=0, weight_hash="aaa")
        save_version_log(log_path, round_num=1, weight_hash="bbb", metrics={"loss": 2.0})

        entries = load_version_log(log_path)
        assert len(entries) == 2
        assert entries[0]["weight_hash"] == "aaa"
        assert entries[1]["metrics"]["loss"] == 2.0

    def test_load_nonexistent(self, tmp_path):
        entries = load_version_log(tmp_path / "nope.json")
        assert entries == []


class TestExtractExpertWeights:
    def test_from_mesh_model(self, tiny_model):
        moe_idx = tiny_model.get_moe_layer_indices()[0]
        state = extract_expert_weights(tiny_model, moe_idx, 0)
        assert "up_proj.weight" in state
        assert "down_proj.weight" in state

    def test_from_moe_layer(self, tiny_model):

        moe_idx = tiny_model.get_moe_layer_indices()[0]
        moe_layer = tiny_model.layers[moe_idx]
        state = extract_expert_weights(moe_layer, layer_idx=0, expert_idx=0)
        assert "up_proj.weight" in state

    def test_wrong_layer_type(self, tiny_model):
        with pytest.raises(TypeError, match="not MoELayer"):
            extract_expert_weights(tiny_model, 0, 0)  # layer 0 is Mamba
