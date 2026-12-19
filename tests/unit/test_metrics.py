"""Tests for training metrics utilities."""

import math

import torch
import pytest

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.utils.metrics import (
    compute_model_loss,
    cross_entropy_loss,
    perplexity,
    evaluate_loss,
    ExpertUtilization,
    collect_expert_utilization,
    router_entropy,
    ThroughputTracker,
)


@pytest.fixture
def tiny_model():
    return MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)


class TestCrossEntropyLoss:
    def test_scalar_output(self, tiny_model):
        ids = torch.randint(0, 50304, (1, 8))
        tgt = torch.randint(0, 50304, (1, 8))
        loss = cross_entropy_loss(tiny_model, ids, tgt)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_finite(self, tiny_model):
        ids = torch.randint(0, 50304, (2, 16))
        tgt = torch.randint(0, 50304, (2, 16))
        loss = cross_entropy_loss(tiny_model, ids, tgt)
        assert torch.isfinite(loss)


class TestPerplexity:
    def test_basic(self):
        assert abs(perplexity(0.0) - 1.0) < 1e-6
        assert abs(perplexity(1.0) - math.e) < 1e-4

    def test_clamp(self):
        # Very large loss should not overflow.
        ppl = perplexity(1000.0)
        assert math.isfinite(ppl)


class TestExpertUtilization:
    def test_update_and_fractions(self):
        eu = ExpertUtilization(n_experts=4)
        indices = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]])
        eu.update(indices)
        fracs = eu.fractions()
        assert fracs.sum().item() == pytest.approx(1.0, abs=1e-5)
        assert fracs.shape == (4,)

    def test_has_collapse(self):
        eu = ExpertUtilization(n_experts=4)
        # All tokens to expert 0.
        indices = torch.tensor([[0, 0]] * 100)
        eu.update(indices)
        assert eu.has_collapse(threshold=0.05)

    def test_no_collapse_balanced(self):
        eu = ExpertUtilization(n_experts=4)
        indices = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]] * 25)
        eu.update(indices)
        assert not eu.has_collapse(threshold=0.05)

    def test_reset(self):
        eu = ExpertUtilization(n_experts=4)
        eu.update(torch.tensor([[0, 1]]))
        eu.reset()
        assert eu.total_tokens == 0
        assert eu.counts.sum() == 0


class TestCollectExpertUtilization:
    def test_returns_moe_layers(self, tiny_model):
        tiny_model.train()
        ids = torch.randint(0, 50304, (1, 8))
        tiny_model(ids)
        util = collect_expert_utilization(tiny_model)
        moe_indices = tiny_model.get_moe_layer_indices()
        assert set(util.keys()) == set(moe_indices)


class TestRouterEntropy:
    def test_returns_moe_layers(self, tiny_model):
        tiny_model.train()
        ids = torch.randint(0, 50304, (1, 8))
        tiny_model(ids)
        ent = router_entropy(tiny_model)
        moe_indices = tiny_model.get_moe_layer_indices()
        assert set(ent.keys()) == set(moe_indices)
        for v in ent.values():
            assert v >= 0


class TestThroughputTracker:
    def test_basic(self):
        t = ThroughputTracker()
        t.start_round()
        info = t.end_round(tokens=1000, evals=10)
        assert "round_time" in info
        assert "tokens_per_sec" in info
        assert info["tokens_per_sec"] > 0


class TestComputeModelLoss:
    def test_plain_ce(self, tiny_model):
        ids = torch.randint(0, 50304, (2, 16))
        tgt = torch.randint(0, 50304, (2, 16))
        loss = compute_model_loss(tiny_model, ids, tgt, mtp_weight=0.0)
        ce_loss = cross_entropy_loss(tiny_model, ids, tgt)
        assert abs(loss.item() - ce_loss.item()) < 1e-5

    def test_mtp_weight_zero_on_mtp_model(self):
        config = MeshModelConfig.tiny_n3()
        model = MeshModel(config, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (2, 16))
        tgt = torch.randint(0, 50304, (2, 16))
        # mtp_weight=0 should use plain CE even on MTP model
        loss = compute_model_loss(model, ids, tgt, mtp_weight=0.0)
        assert torch.isfinite(loss)
        assert loss.dim() == 0

    def test_mtp_loss_differs_from_ce(self):
        config = MeshModelConfig.tiny_n3()
        model = MeshModel(config, use_mamba_stub=True)
        torch.manual_seed(42)
        ids = torch.randint(0, 50304, (2, 32))
        tgt = torch.randint(0, 50304, (2, 32))
        ce = compute_model_loss(model, ids, tgt, mtp_weight=0.0)
        mtp = compute_model_loss(model, ids, tgt, mtp_weight=0.3)
        # MTP adds extra loss terms, so values should differ
        assert torch.isfinite(mtp)
        assert mtp.item() != ce.item()

    def test_mtp_loss_on_non_mtp_model(self, tiny_model):
        # mtp_weight > 0 on a model without MTP heads should fall back to CE
        ids = torch.randint(0, 50304, (2, 16))
        tgt = torch.randint(0, 50304, (2, 16))
        loss = compute_model_loss(tiny_model, ids, tgt, mtp_weight=0.3)
        ce_loss = cross_entropy_loss(tiny_model, ids, tgt)
        assert abs(loss.item() - ce_loss.item()) < 1e-5


class TestEvaluateLossModeRestore:
    def test_restores_eval_mode(self, tiny_model):
        from mesh.data.loader import TokenDataset
        import tempfile
        import os
        import numpy as np

        # Create a tiny dataset
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            tokens = np.random.randint(0, 50304, size=8192, dtype=np.uint16)
            tokens.tofile(f)
            tmpfile = f.name

        try:
            dataset = TokenDataset(tmpfile, seq_len=32)
            tiny_model.eval()
            evaluate_loss(
                tiny_model,
                dataset,
                batch_size=2,
                n_batches=2,
                seq_len=32,
                device=torch.device("cpu"),
            )
            assert not tiny_model.training, "Model should stay in eval mode"
        finally:
            os.unlink(tmpfile)

    def test_restores_train_mode(self, tiny_model):
        from mesh.data.loader import TokenDataset
        import tempfile
        import os
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            tokens = np.random.randint(0, 50304, size=8192, dtype=np.uint16)
            tokens.tofile(f)
            tmpfile = f.name

        try:
            dataset = TokenDataset(tmpfile, seq_len=32)
            tiny_model.train()
            evaluate_loss(
                tiny_model,
                dataset,
                batch_size=2,
                n_batches=2,
                seq_len=32,
                device=torch.device("cpu"),
            )
            assert tiny_model.training, "Model should be restored to train mode"
        finally:
            os.unlink(tmpfile)
