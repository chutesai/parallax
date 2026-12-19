from unittest.mock import patch

import pytest
import torch

from mesh.model import doc_context
from mesh.model.gdn2 import GatedDeltaNet2Layer


def reference(monkeypatch):
    monkeypatch.setenv("MESH_REQUIRE_FAST_GDN2", "0")
    with patch("mesh.model.gdn2._load_nvidia_gdn2_class", side_effect=ImportError):
        return GatedDeltaNet2Layer(8, 2, 4, chunk_size=64)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("bounds", [[0, 1, 63, 64, 65, 129, 130], [0, 64, 129, 130], list(range(18))])
def test_packed_outputs_and_gradients(monkeypatch, training, bounds):
    torch.manual_seed(17)
    model = reference(monkeypatch).train(training)
    length = bounds[-1]
    # Different layouts in two rows; row starts always reset.
    other = [0, 2, length] if length > 2 else bounds
    flat_bounds = bounds + [length + t for t in other[1:]]
    docs = doc_context.doc_start_from_cu_seqlens(flat_bounds, batch=2, seq_len=length)
    x = torch.randn(2, length, 8, requires_grad=True)
    probe = torch.randn_like(x)
    with doc_context.active(docs):
        packed = model(x)
    # Checkpoint backward intentionally runs OUTSIDE active().
    params = tuple(model.parameters())
    packed_grads = torch.autograd.grad((packed * probe).sum(), (x, *params))
    outputs = []
    for row, cuts in enumerate((bounds, other)):
        outputs.append(torch.cat([model(x[row:row + 1, a:b]) for a, b in zip(cuts, cuts[1:])], dim=1))
    alone = torch.cat(outputs)
    alone_grads = torch.autograd.grad((alone * probe).sum(), (x, *params))
    torch.testing.assert_close(packed, alone, atol=2e-6, rtol=2e-6)
    for actual, expected in zip(packed_grads, alone_grads):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_flag_off_bitwise_identity(monkeypatch):
    torch.manual_seed(19)
    model = reference(monkeypatch)
    x = torch.randn(2, 70, 8, requires_grad=True)
    params = tuple(model.parameters())
    with doc_context.active(None):
        actual = model(x)
    actual_grads = torch.autograd.grad(actual.sum(), (x, *params))
    expected = model._forward_sequence(x)
    expected_grads = torch.autograd.grad(expected.sum(), (x, *params))
    assert torch.equal(actual, expected)
    assert all(torch.equal(a, b) for a, b in zip(actual_grads, expected_grads))


def test_fast_path_fails_closed_before_backend(monkeypatch):
    model = reference(monkeypatch)
    class Backend(torch.nn.Module):
        def forward(self, *args, **kwargs):
            pytest.fail("unsafe backend was called")
    model._fast_impl = Backend()
    x = torch.randn(1, 5, 8)
    with doc_context.active(torch.zeros(1, 5, dtype=torch.int32)):
        with pytest.raises(RuntimeError, match="staged varlen metadata"):
            model(x)


def test_conflicting_or_mismatched_context_rejected(monkeypatch):
    model = reference(monkeypatch)
    x = torch.randn(1, 5, 8)
    with doc_context.active(torch.zeros(1, 4, dtype=torch.int32)):
        with pytest.raises(RuntimeError, match="must match"):
            model(x)
    with doc_context.active(torch.zeros(1, 5, dtype=torch.int32)):
        with pytest.raises(RuntimeError, match="cannot combine"):
            model(x, cu_seqlens=torch.tensor([0, 5]))


def test_dense_reset_anchor_clamp_changes_same_token_score():
    # Exact arithmetic q[t] k[t] exp(gcum[t]-gcum[t]) == 1.
    # The pinned forward instead multiplies two separately clamped factors.
    cumulative = -32.0 * torch.arange(1, 17, dtype=torch.float32) / 0.6931471805599453
    centered = cumulative - cumulative[8]
    factor = torch.exp2(centered.clamp(max=110)) * torch.exp2((-centered).clamp(max=110))
    assert factor[0] != 1  # even the token's OWN write is corrupted
    assert factor.min() == 0  # underflow destroys the diagonal cancellation
