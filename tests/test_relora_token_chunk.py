"""Expert tiling retains token routes, loss scale, and all gradient contributions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mesh.model.federated_relora as fr
from mesh.model.moe_offload import offloaded_routed_forward


def test_token_chunk_mapping_and_gradients(monkeypatch):
    seen = []
    bank = torch.randn(4, 3, 3, requires_grad=True)

    def assignments(runtime, x, expert_ids, token_ids, weights):
        seen.append((x.shape[0], expert_ids.detach().clone()))
        y = torch.bmm(bank[expert_ids], x[token_ids].unsqueeze(-1)).squeeze(-1)
        return torch.zeros_like(x).index_add(0, token_ids, y * weights[:, None])

    monkeypatch.setattr(fr, "federated_relora_assignments_forward", assignments)
    torch.manual_seed(41)
    x = torch.randn(19, 3, requires_grad=True)
    w = torch.rand(19, 2, requires_grad=True)
    ids = torch.arange(38).reshape(19, 2) % 4
    layer = SimpleNamespace(_offload_state=SimpleNamespace(federated_relora=object()))
    monkeypatch.setenv("MESH_FEDERATED_RELORA_TOKEN_CHUNK", "0")
    expected = offloaded_routed_forward(layer, x, ids, w)
    expected_grads = torch.autograd.grad(expected.square().mean(), [x, w, bank])
    seen.clear()
    monkeypatch.setenv("MESH_FEDERATED_RELORA_TOKEN_CHUNK", "7")
    actual = offloaded_routed_forward(layer, x, ids, w)
    actual_grads = torch.autograd.grad(actual.square().mean(), [x, w, bank])
    assert [n for n, _ in seen] == [7, 7, 5]
    assert torch.equal(torch.cat([i for _, i in seen]), ids.flatten())
    torch.testing.assert_close(actual, expected)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fuse", [False, True])
def test_chunked_relora_dense_reference_and_owner_update(monkeypatch, fuse):
    # Reuse the full routed-op fixture, including its independent dense
    # gradients and an actual owner Muon update. Redirect only its entrypoint
    # through our token tiler. The production CUTLASS path needs a separate
    # full-model smoke; this fixture uses the existing FP4 reference backend.
    path = Path(__file__).with_name("test_federated_relora.py")
    spec = importlib.util.spec_from_file_location("relora_dense_fixture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []
    original = fr.federated_relora_assignments_forward

    def count(*args):
        calls.append(args[1].shape[0])
        return original(*args)

    def routed(runtime, x, ids, token_ids, weights):
        topk = ids.numel() // x.shape[0]
        torch.testing.assert_close(token_ids, torch.arange(x.shape[0], device=x.device).repeat_interleave(topk))
        runtime.state.federated_relora = runtime
        layer = SimpleNamespace(_offload_state=runtime.state)
        return offloaded_routed_forward(layer, x, ids.view(-1, topk), weights.view(-1, topk))

    monkeypatch.setattr(fr, "federated_relora_assignments_forward", count)
    monkeypatch.setattr(mod, "federated_relora_assignments_forward", routed)
    monkeypatch.setenv("MESH_FEDERATED_RELORA_TOKEN_CHUNK", "17")
    mod.test_exact_relora_custom_autograd_matches_dense_reference(
        expert_activation="relu2", activation_recompute="full", fused_routing=True,
        fuse_relu2_forward_inputs=fuse, up_cache="bf16",
    )
    assert calls == [17, 17, 17, 13]
