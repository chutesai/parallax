"""DEV bisect controls: isolation and exact kappa outputs/gradients on CPU."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from mesh.data.packed_docs import docmask_rows
from mesh.model import doc_context
from mesh.model.attention import AttentionLayer, MLAAttentionLayer, MSAAttentionLayer
from mesh.model.gdn2 import GatedDeltaNet2Layer


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("MESH_DOCMASK", "1")
    for name in doc_context.DEV_COMPONENTS:
        monkeypatch.delenv(f"MESH_DOCMASK_DEV_{name.upper()}", raising=False)
    monkeypatch.delenv("MESH_LAMBDA_SEAL", raising=False)
    monkeypatch.setenv("MESH_SWA_FLEX", "0")
    monkeypatch.setenv("MSA_FORCE_TORCH", "1")


def test_defaults():
    assert doc_context.effective_components() == dict(attn=True, gdn2=True, loss=True)


@pytest.mark.parametrize("component", doc_context.DEV_COMPONENTS)
def test_exactly_one_component_reverts(monkeypatch, component):
    monkeypatch.setenv(f"MESH_DOCMASK_DEV_{component.upper()}", "0")
    assert doc_context.effective_components() == {k: k != component for k in doc_context.DEV_COMPONENTS}
    docs = torch.tensor([[0, 0, 2, 2]], dtype=torch.int32)
    with doc_context.active(docs):
        for mixer in ("attn", "gdn2"):
            assert (doc_context.current(mixer) is None) == (component == mixer)
    batch = docmask_rows([np.array([7, 128001, 8, 9, 10])])
    assert (batch.targets[0, 1].item() == -100) == (component != "loss")
    assert torch.equal(batch.doc_start, docs)


@pytest.mark.parametrize("master", ["0", "1"])
@pytest.mark.parametrize("component", doc_context.DEV_COMPONENTS)
@pytest.mark.parametrize("value", ["0", "1"])
def test_seal_refuses_any_explicit_dev_switch(monkeypatch, master, component, value):
    monkeypatch.setenv("MESH_DOCMASK", master)
    monkeypatch.setenv("MESH_LAMBDA_SEAL", "1")
    monkeypatch.setenv(f"MESH_DOCMASK_DEV_{component.upper()}", value)
    with pytest.raises(ValueError, match="dev only"):
        doc_context.docmask_enabled()


def test_seal_allows_defaults(monkeypatch):
    monkeypatch.setenv("MESH_LAMBDA_SEAL", "1")
    assert all(doc_context.effective_components().values())


@pytest.mark.parametrize("component", doc_context.DEV_COMPONENTS)
def test_invalid_values_fail_closed(monkeypatch, component):
    monkeypatch.setenv(f"MESH_DOCMASK_DEV_{component.upper()}", "typo")
    with pytest.raises(ValueError, match="expected 0/1"):
        doc_context.effective_components()


@pytest.mark.parametrize("kind", ["swa", "mla", "msa", "gdn2"])
def test_mixer_disabled_matches_flag_off_bitwise(monkeypatch, kind):
    torch.manual_seed(34)
    if kind == "gdn2":
        monkeypatch.setenv("MESH_REQUIRE_FAST_GDN2", "0")
        with patch("mesh.model.gdn2._load_nvidia_gdn2_class", side_effect=ImportError):
            layer = GatedDeltaNet2Layer(8, 2, 4, chunk_size=64)
    elif kind == "msa":
        layer = MSAAttentionLayer(d_model=8, n_q_heads=2, n_kv_heads=1,
            head_dim=128, max_seq_len=64, sparse_topk=4, index_loss_weight=0.0,
            index_warmup_steps=100)
    else:
        kwargs = dict(d_model=8, n_q_heads=2, n_kv_heads=1, head_dim=4,
                      max_seq_len=64, sliding_window_size=3)
        if kind == "mla":
            kwargs["kv_latent_dim"] = 8
        layer = (MLAAttentionLayer if kind == "mla" else AttentionLayer)(**kwargs)
    component = "gdn2" if kind == "gdn2" else "attn"
    monkeypatch.setenv(f"MESH_DOCMASK_DEV_{component.upper()}", "0")
    x = torch.randn(1, 9, 8, requires_grad=True)
    params = tuple(layer.parameters())
    with doc_context.active(torch.tensor([[0]*4 + [4]*5], dtype=torch.int32)):
        actual = layer(x)
    actual_grads = torch.autograd.grad(actual.sum(), (x, *params), allow_unused=True)
    monkeypatch.setenv("MESH_DOCMASK", "0")
    with doc_context.active(None):
        expected = layer(x)
    expected_grads = torch.autograd.grad(expected.sum(), (x, *params), allow_unused=True)
    assert torch.equal(actual, expected)
    for a, b in zip(actual_grads, expected_grads):
        assert (a is None and b is None) or torch.equal(a, b)


def test_loss_disabled_labels_loss_and_gradients_match_flag_off(monkeypatch):
    monkeypatch.setenv("MESH_DOCMASK_DEV_LOSS", "0")
    chunk = np.array([7, 15, 8, 9, 10])
    actual = docmask_rows([chunk], eos_id=15)
    plain = torch.from_numpy(chunk[1:]).reshape(1, -1)
    assert torch.equal(actual.targets, plain)
    torch.manual_seed(8)
    logits = torch.randn(4, 16, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(logits, actual.targets.flatten())
    grad, = torch.autograd.grad(loss, logits)
    monkeypatch.setenv("MESH_DOCMASK", "0")
    ref_loss = torch.nn.functional.cross_entropy(logits, plain.flatten())
    ref_grad, = torch.autograd.grad(ref_loss, logits)
    assert torch.equal(loss, ref_loss) and torch.equal(grad, ref_grad)
