"""Smoke tests for the training scripts.

Uses a tiny synthetic dataset to verify the full training loop runs
without errors. Does NOT test convergence — that requires real data
and GPU hardware (Phase 5 gate criteria).
"""

import numpy as np
import pytest
import torch

from mesh.data.loader import TokenDataset, BatchIterator
from mesh.eggroll import ESConfig, EggrollOptimizer
from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.utils.checkpointing import save_checkpoint, load_checkpoint
from mesh.utils.metrics import cross_entropy_loss, evaluate_loss


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create a minimal synthetic dataset."""
    rng = np.random.Generator(np.random.PCG64(42))
    tokens = rng.integers(0, 50304, size=50000, dtype=np.uint16)
    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    tokens[:45000].tofile(str(train_path))
    tokens[45000:].tofile(str(val_path))
    return tmp_path


class TestESTrainingSmoke:
    def test_es_training_loop(self, tiny_dataset, tmp_path):
        """Run 5 ES rounds on CPU with stub mamba."""
        device = torch.device("cpu")
        config = MeshModelConfig.tiny()
        model = MeshModel(config, use_mamba_stub=True).to(device)

        train_ds = TokenDataset(tiny_dataset / "train.bin", seq_len=32)
        val_ds = TokenDataset(tiny_dataset / "val.bin", seq_len=32)
        train_iter = BatchIterator(train_ds, batch_size=2, batches_per_round=1, base_seed=42)

        specs = model.get_es_param_specs(rank=1)[:5]  # small subset for speed
        es_config = ESConfig(population_size=4, sigma=0.02, learning_rate=0.001)
        optimizer = EggrollOptimizer(model, specs, es_config, base_seed=42)

        losses = []
        for round_num in range(5):
            batches = train_iter.get_round_batches(round_num)

            def make_loss_fn(bl):
                def fn(m):
                    total = torch.tensor(0.0)
                    for ids, tgt in bl:
                        total = total + cross_entropy_loss(m, ids, tgt)
                    return total / len(bl)

                return fn

            mean_loss = optimizer.step(round_num, make_loss_fn(batches))
            losses.append(mean_loss)
            assert mean_loss > 0
            assert not np.isnan(mean_loss)

        # Verify eval works.
        val_loss = evaluate_loss(
            model, val_ds, batch_size=2, n_batches=3, seq_len=32, device=device
        )
        assert val_loss > 0

        # Verify checkpoint roundtrip.
        ckpt_path = tmp_path / "ckpt.pt"
        save_checkpoint(ckpt_path, model, optimizer, round_num=4)

        model2 = MeshModel(config, use_mamba_stub=True)
        specs2 = model2.get_es_param_specs(rank=1)[:5]
        opt2 = EggrollOptimizer(model2, specs2, es_config, base_seed=42)
        info = load_checkpoint(ckpt_path, model2, opt2)
        assert info["round_num"] == 4


class TestBackpropTrainingSmoke:
    def test_backprop_training_loop(self, tiny_dataset):
        """Run 5 backprop steps on CPU with stub mamba."""
        device = torch.device("cpu")
        config = MeshModelConfig.tiny()
        model = MeshModel(config, use_mamba_stub=True).to(device)

        train_ds = TokenDataset(tiny_dataset / "train.bin", seq_len=32)
        val_ds = TokenDataset(tiny_dataset / "val.bin", seq_len=32)
        train_iter = BatchIterator(train_ds, batch_size=2, batches_per_round=1, base_seed=42)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        model.train()

        losses = []
        for step in range(5):
            ids, tgt = train_iter.get_batch(round_num=step, batch_idx=0)
            ids, tgt = ids.to(device), tgt.to(device)

            loss = cross_entropy_loss(model, ids, tgt)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())
            assert loss.item() > 0

        # Loss should decrease at least slightly with backprop.
        # (Not guaranteed with 5 steps and random data, but should not diverge.)
        assert all(not np.isnan(layer_idx) for layer_idx in losses)

        # Eval.
        val_loss = evaluate_loss(
            model, val_ds, batch_size=2, n_batches=3, seq_len=32, device=device
        )
        assert val_loss > 0


class TestDataParity:
    def test_same_data_same_seed(self, tiny_dataset):
        """ES and backprop scripts use identical data when given same seed."""
        ds = TokenDataset(tiny_dataset / "train.bin", seq_len=32)
        iter1 = BatchIterator(ds, batch_size=2, batches_per_round=1, base_seed=42)
        iter2 = BatchIterator(ds, batch_size=2, batches_per_round=1, base_seed=42)

        for round_num in range(10):
            ids1, tgt1 = iter1.get_batch(round_num=round_num, batch_idx=0)
            ids2, tgt2 = iter2.get_batch(round_num=round_num, batch_idx=0)
            assert torch.equal(ids1, ids2)
            assert torch.equal(tgt1, tgt2)
