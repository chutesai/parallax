"""Block-level recomputation preserves BAR gradients, RNG and state accounting."""
import copy

import pytest
import torch
from torch import nn

from mesh.model.block_attn_res import BlockAttnRes
from mesh.model.hybrid import MeshModel
from mesh.model.recompute_guard import is_recompute


class CountedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(0.2)
        self.observed = 0
        self.replayed = 0

    def forward(self, x):
        if is_recompute():
            self.replayed += 1
        else:
            self.observed += 1
        return x + self.drop(self.proj(x).tanh())


def fixture(layer_checkpoint):
    model = MeshModel.__new__(MeshModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(CountedResidual(16) for _ in range(7))
    model.block_attn_res = nn.ModuleList(BlockAttnRes(16) for _ in range(7))
    model.block_attn_res_head = BlockAttnRes(16)
    model._block_attn_res_mode = "paper"
    model._block_attn_res_block_size = 3  # Includes a short final block.
    model._adaptive_loop_layers = {}
    model._atlas_memory_map = {}
    model._act_checkpoint = layer_checkpoint
    model._layer_profile = False
    with torch.no_grad():
        for bar in [*model.block_attn_res, model.block_attn_res_head]:
            bar.proj.weight.normal_(0, 0.1)
    return model


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("nested", [False, True])
def test_block_checkpoint_preserves_training(nested, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(931)
    baseline = fixture(False).to(device)
    candidate = copy.deepcopy(baseline)
    candidate._act_checkpoint = nested
    x = torch.randn(2, 13, 16, device=device, requires_grad=True)
    cx = x.detach().clone().requires_grad_()
    monkeypatch.setenv("MESH_BLOCK_CKPT", "0")
    monkeypatch.setenv("MESH_RECOMPUTE_GUARD", "1")
    monkeypatch.setenv("MESH_BAR_BLOCK_CHECKPOINT", "0")
    torch.manual_seed(412)
    expected = baseline._forward_block_attn_res(x)
    expected.square().mean().backward()
    expected_rng = torch.get_rng_state().clone()
    expected_cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
    monkeypatch.setenv("MESH_BAR_BLOCK_CHECKPOINT", "1")
    torch.manual_seed(412)
    actual = candidate._forward_block_attn_res(cx)
    actual.square().mean().backward()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cx.grad, x.grad, atol=1e-5, rtol=1e-5)
    for (n, p), (cn, cp) in zip(baseline.named_parameters(), candidate.named_parameters()):
        assert n == cn
        torch.testing.assert_close(cp.grad, p.grad, atol=1e-5, rtol=1e-5, msg=n)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    if expected_cuda_rng is not None:
        assert torch.equal(torch.cuda.get_rng_state(), expected_cuda_rng)
    assert all(layer.observed == 1 for layer in candidate.layers)
    assert all(layer.replayed >= 1 for layer in candidate.layers)
    assert not is_recompute()
