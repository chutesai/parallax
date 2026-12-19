"""Tests for Multi-Token Prediction (MTP)."""

from dataclasses import replace

import torch

from mesh.model.config import MeshModelConfig
from mesh.model.hybrid import MeshModel
from mesh.model.mtp import MTPHead, mtp_loss


class TestMTPHead:
    def test_output_shapes(self):
        head = MTPHead(d_model=64, vocab_size=100)
        head.lm_head = torch.nn.Linear(64, 100, bias=False)
        hidden = torch.randn(2, 10, 64)
        prev = torch.randn(2, 10, 64)
        logits, h = head(hidden, prev)
        assert logits.shape == (2, 10, 100)
        assert h.shape == (2, 10, 64)


class TestMTPLoss:
    def test_main_only(self):
        """With no MTP heads, loss should equal plain CE."""
        main_logits = torch.randn(2, 10, 100)
        targets = torch.randint(0, 100, (2, 10))
        loss = mtp_loss(main_logits, [], targets, mtp_weight=0.3)
        expected = torch.nn.functional.cross_entropy(
            main_logits.reshape(-1, 100), targets.reshape(-1)
        )
        assert torch.allclose(loss, expected)

    def test_with_mtp_heads(self):
        """Loss should be higher with MTP heads contributing."""
        main_logits = torch.randn(2, 10, 100)
        mtp_logits = [torch.randn(2, 10, 100), torch.randn(2, 10, 100)]
        targets = torch.randint(0, 100, (2, 10))
        loss = mtp_loss(main_logits, mtp_logits, targets, mtp_weight=0.3)
        main_only = mtp_loss(main_logits, [], targets, mtp_weight=0.3)
        # MTP adds to loss (unless by coincidence it's zero).
        assert loss.item() != main_only.item()

    def test_target_alignment(self):
        """MTP head k should predict targets[:, k:]."""
        B, S, V = 2, 10, 50
        main_logits = torch.randn(B, S, V, requires_grad=True)
        mtp1 = torch.randn(B, S, V, requires_grad=True)
        targets = torch.randint(0, V, (B, S))

        loss = mtp_loss(main_logits, [mtp1], targets, mtp_weight=1.0)
        loss.backward()

        # mtp1[:, :-1] should be used (predicts targets[:, 1:]).
        # So gradient at mtp1[:, -1] should be zero (not used for head k=1).
        assert mtp1.grad[:, -1].abs().sum() == 0

    def test_gradient_flows_through_all_heads(self):
        """Gradient should flow through main + all MTP heads."""
        B, S, V = 2, 10, 50
        main_logits = torch.randn(B, S, V, requires_grad=True)
        mtp1 = torch.randn(B, S, V, requires_grad=True)
        mtp2 = torch.randn(B, S, V, requires_grad=True)
        targets = torch.randint(0, V, (B, S))

        loss = mtp_loss(main_logits, [mtp1, mtp2], targets, mtp_weight=0.3)
        loss.backward()

        assert main_logits.grad is not None
        assert mtp1.grad is not None
        assert mtp2.grad is not None

    def test_short_sequence(self):
        """If sequence too short for MTP head k, that head is skipped."""
        B, V = 2, 50
        main_logits = torch.randn(B, 1, V, requires_grad=True)
        mtp1 = torch.randn(B, 1, V, requires_grad=True)
        targets = torch.randint(0, V, (B, 1))

        # targets.size(1) = 1, k=1, so 1 <= 1 -> skip MTP head.
        loss = mtp_loss(main_logits, [mtp1], targets, mtp_weight=0.3)
        loss.backward()
        # mtp1 should have no gradient (was skipped).
        assert mtp1.grad is None or mtp1.grad.abs().sum() == 0


class TestMTPIntegration:
    def _mtp_config(self, shared=False):
        return replace(
            MeshModelConfig.tiny(),
            mtp_n_heads=2,
            mtp_shared_weights=shared,
        )

    def test_forward_with_mtp(self):
        cfg = self._mtp_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (2, 16))
        main_logits, mtp_logits = model.forward_with_mtp(ids)
        assert main_logits.shape == (2, 16, 50304)
        assert len(mtp_logits) == 2
        for ml in mtp_logits:
            assert ml.shape == (2, 16, 50304)

    def test_forward_unchanged(self):
        """Standard forward() should work identically regardless of MTP."""
        cfg = self._mtp_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (1, 8))
        out = model(ids)
        assert out.shape == (1, 8, 50304)

    def test_mtp_heads_share_lm_head(self):
        cfg = self._mtp_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        for head in model.mtp_heads:
            assert head.lm_head is model.lm_head

    def test_no_mtp_heads_when_disabled(self):
        cfg = MeshModelConfig.tiny()  # mtp_n_heads=0
        model = MeshModel(cfg, use_mamba_stub=True)
        assert len(model.mtp_heads) == 0

    def test_mtp_end_to_end_loss(self):
        """Full forward + loss computation."""
        cfg = self._mtp_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        ids = torch.randint(0, 50304, (2, 16))
        targets = torch.randint(0, 50304, (2, 16))

        main_logits, mtp_logits = model.forward_with_mtp(ids)
        loss = mtp_loss(main_logits, mtp_logits, targets, mtp_weight=0.3)
        assert loss.item() > 0
        assert torch.isfinite(loss)

    def test_count_params_with_mtp(self):
        cfg = self._mtp_config()
        counts = cfg.count_params()
        assert counts["mtp"] > 0
        # Each head: d_model + 2*d_model*d_model = 256 + 2*256*256 = 131,328
        expected_per_head = 256 + 2 * 256 * 256
        assert counts["mtp"] == 2 * expected_per_head

    def test_es_param_specs_include_mtp(self):
        """MTP proj weights should be picked up by get_es_param_specs."""
        cfg = self._mtp_config()
        model = MeshModel(cfg, use_mamba_stub=True)
        specs = model.get_es_param_specs(rank=1)
        spec_names = {s.name for s in specs}
        assert any("mtp_heads" in n for n in spec_names)
