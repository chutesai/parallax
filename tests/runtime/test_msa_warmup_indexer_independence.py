"""Indexer selection cannot explain a dense-warmup validation penalty."""
import pytest
import torch

from mesh.model.attention import MSAAttentionLayer


@pytest.mark.parametrize("bundled", [False, True])
def test_dense_warmup_eval_ignores_indexer_selection(monkeypatch, bundled):
    monkeypatch.setenv("MESH_REQUIRE_MSA_QSTAT", "0")
    monkeypatch.setenv("MESH_MSA_READINESS_GATE", "0")
    layer = MSAAttentionLayer(
        d_model=32, n_q_heads=2, n_kv_heads=1, max_seq_len=128,
        index_warmup_steps=2048,
    ).eval()
    layer.set_indexer_bundle_mode(bundled)
    layer.set_training_step(1536)
    x = torch.randn(1, 16, 32)

    def selector(*args, **kwargs):
        raise RuntimeError("selector was called")

    monkeypatch.setattr(layer, "_build_q2k_indices", selector)
    with torch.no_grad():
        before = layer(x)
        for name in ("index_q_down", "index_q_up", "index_k_down", "index_k_up"):
            getattr(layer, name).weight.fill_(100.0)
            getattr(layer, name + "_active").fill_(100.0)
        after = layer(x)
    assert layer.last_msa_backend == "dense_warmup"
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    layer.set_training_step(2048)
    with pytest.raises(RuntimeError, match="selector was called"):
        layer(x)
