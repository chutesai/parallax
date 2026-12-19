"""Packed documents through the model paths (WP D; CONTEXT_ELONGATION.md 8C).

CPU reference pins: with ``cu_seqlens`` carrying document boundaries, the
dense AttentionLayer (document-causal SDPA fallback), the MSA layer (per-
document re-blocking of the selector + torch sparse reference) and the GDN2
CPU fallback each produce exactly what running every document alone
produces; the trivial per-row ``cu`` is the unpacked path; a row start that
is not a boundary is refused; the index aux loss is merged token-weighted;
and the chunked LM loss with ``ignore_index`` equals the manual masked mean
with zero gradient on ignored rows while the unmasked call is unchanged.
"""
from __future__ import annotations

import types

import pytest
import torch

from mesh.model.attention import (
    AttentionLayer,
    MSAAttentionLayer,
    is_packed_documents,
    packed_document_attention_mask,
    packed_document_bounds,
)
from mesh.utils.linear_cross_entropy import chunked_lm_mtp_loss, chunked_linear_cross_entropy


def _cu(bounds):
    return torch.tensor(bounds, dtype=torch.int32)


def _per_document(layer, x, bounds, **kw):
    flat = x.reshape(-1, x.shape[-1])
    outs = [layer(flat[a:b].unsqueeze(0), **kw).squeeze(0) for a, b in zip(bounds, bounds[1:])]
    return torch.cat(outs, dim=0).reshape(x.shape)


# --------------------------------------------------------------------------- helpers


def test_packed_document_helpers():
    cu = _cu([0, 3, 8, 12, 16])
    assert packed_document_bounds(cu, batch=2, seq_len=8) == [0, 3, 8, 12, 16]
    assert is_packed_documents(cu, batch=2) and not is_packed_documents(_cu([0, 8, 16]), batch=2)
    assert not is_packed_documents(None, batch=2)
    with pytest.raises(RuntimeError, match="row 1 start"):
        packed_document_bounds(_cu([0, 3, 12, 16]), batch=2, seq_len=8)
    with pytest.raises(RuntimeError, match="span"):
        packed_document_bounds(_cu([0, 3, 8]), batch=2, seq_len=8)
    with pytest.raises(RuntimeError, match="increasing"):
        packed_document_bounds(_cu([0, 8, 8, 16]), batch=2, seq_len=8)
    mask = packed_document_attention_mask(cu, batch=2, seq_len=8, device="cpu")
    assert mask.shape == (2, 1, 8, 8)
    # row 0: docs [0,3) and [3,8): query 4 sees keys 3..4 only
    assert mask[0, 0, 4].tolist() == [False, False, False, True, True, False, False, False]
    assert mask[0, 0, 2].tolist() == [True, True, True, False, False, False, False, False]
    win = packed_document_attention_mask(cu, batch=2, seq_len=8, device="cpu", window=2)
    assert win[0, 0, 7].tolist() == [False] * 6 + [True, True]


# --------------------------------------------------------------------------- dense attention


@pytest.mark.parametrize("window", [None, 3])
def test_attention_layer_packed_equals_per_document(window):
    torch.manual_seed(0)
    layer = AttentionLayer(d_model=32, n_q_heads=2, n_kv_heads=1, head_dim=16, max_seq_len=64,
                           sliding_window_size=window).eval()
    x = torch.randn(2, 12, 32)
    bounds = [0, 5, 12, 17, 24]
    with torch.no_grad():
        packed = layer(x, cu_seqlens=_cu(bounds), max_seqlen=7)
        ref = _per_document(layer, x, bounds)
        plain = layer(x)
    assert torch.allclose(packed, ref, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(packed, plain, atol=1e-4)     # the segments matter


# --------------------------------------------------------------------------- MSA


def _msa(monkeypatch, *, index_loss_weight=0.0):
    monkeypatch.setenv("MSA_FORCE_TORCH", "1")
    torch.manual_seed(1)
    layer = MSAAttentionLayer(d_model=32, n_q_heads=2, n_kv_heads=1, head_dim=128, max_seq_len=1024,
                              sparse_topk=4, index_loss_weight=index_loss_weight, index_warmup_steps=1)
    layer.set_training_step(5)          # past the dense warmup: the sparse torch reference runs
    return layer


def test_msa_packed_equals_per_document_and_trivial_cu_is_unpacked(monkeypatch):
    layer = _msa(monkeypatch).eval()
    x = torch.randn(1, 300, 32)
    bounds = [0, 130, 260, 300]
    with torch.no_grad():
        packed = layer(x, cu_seqlens=_cu(bounds), max_seqlen=130)
        ref = _per_document(layer, x, bounds)
        plain = layer(x)
        trivial = layer(x, cu_seqlens=_cu([0, 300]), max_seqlen=300)
    assert torch.allclose(packed, ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(trivial, plain, atol=1e-6)
    assert not torch.allclose(packed, plain, atol=1e-3)
    with pytest.raises(RuntimeError, match="row 1 start"):
        layer(torch.randn(2, 8, 32), cu_seqlens=_cu([0, 5, 9, 16]), max_seqlen=7)
    # a cu with exactly batch+1 entries that is NOT the per-row arange takes
    # the historical fixed-length path and its refusal (unchanged behaviour)
    with pytest.raises(RuntimeError, match="fixed-length"):
        layer(torch.randn(2, 8, 32), cu_seqlens=_cu([0, 5, 16]), max_seqlen=11)


def test_msa_aux_loss_merges_token_weighted_and_grads_flow(monkeypatch):
    layer = _msa(monkeypatch, index_loss_weight=0.5).train()
    layer._index_aux_due = True
    x = torch.randn(1, 260, 32, requires_grad=True)
    bounds = [0, 100, 260]
    out = layer(x, cu_seqlens=_cu(bounds), max_seqlen=160)
    merged = layer.last_aux_loss
    assert merged is not None
    # per-document aux losses, weighted by tokens
    flat = x.detach().reshape(-1, 32)
    parts = []
    for a, b in zip(bounds, bounds[1:]):
        layer._index_aux_due = True
        layer(flat[a:b].unsqueeze(0))
        parts.append((b - a, float(layer.last_aux_loss)))
    expect = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    assert abs(float(merged) - expect) < 1e-4
    (out.sum() + merged).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in ("last_index_kl", "last_index_js", "last_index_topk_recall"):
        assert getattr(layer, name) is not None


# --------------------------------------------------------------------------- GDN2 CPU fallback


def test_gdn2_cpu_fallback_resets_state_per_document():
    try:
        from mesh.model.gdn2 import GatedDeltaNet2Layer
        layer = GatedDeltaNet2Layer(d_model=16, n_heads=2, head_dim=8, chunk_size=4).eval()
    except Exception as exc:  # noqa: BLE001 - the external GDN2 stack is optional on CPU
        pytest.skip(f"GDN2 layer unavailable here: {exc!r}")
    if getattr(layer, "_fast_impl", None) is not None:
        pytest.skip("fast GDN2 kernel present: packed semantics are the kernel's (GPU qualification)")
    torch.manual_seed(2)
    x = torch.randn(1, 20, 16)
    bounds = [0, 7, 13, 20]
    with torch.no_grad():
        packed = layer(x, cu_seqlens=_cu(bounds))
        ref = _per_document(layer, x, bounds)
        plain = layer(x)
    assert torch.allclose(packed, ref, atol=1e-5)
    assert not torch.allclose(packed, plain, atol=1e-4)


# --------------------------------------------------------------------------- loss mask


class _Head(torch.nn.Module):
    def __init__(self, d, v):
        super().__init__()
        self.lm_head = torch.nn.Linear(d, v, bias=False)
        self._mtp_n_depths = 0
        self.config = types.SimpleNamespace(mtp_loss_weight=0.0)


def test_chunked_ce_ignore_index_masks_loss_and_gradient():
    torch.manual_seed(3)
    d, v = 8, 11
    model = _Head(d, v)
    hidden = torch.randn(2, 6, d, requires_grad=True)
    targets = torch.randint(0, v, (2, 6))
    targets[0, 4:] = -100
    targets[1, 5] = -100
    loss = chunked_lm_mtp_loss(model, hidden, targets, chunk_size=4, ignore_index=-100)
    logits = hidden.reshape(-1, d) @ model.lm_head.weight.t()
    manual = torch.nn.functional.cross_entropy(logits.float(), targets.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss, manual, atol=1e-6)
    loss.backward()
    grad = hidden.grad.reshape(-1, d)
    ignored = (targets.reshape(-1) == -100)
    assert torch.all(grad[ignored] == 0)
    assert torch.isfinite(grad).all() and grad[~ignored].abs().sum() > 0
    # reference gradient through autograd on the manual loss
    hidden2 = hidden.detach().clone().requires_grad_(True)
    manual2 = torch.nn.functional.cross_entropy(
        (hidden2.reshape(-1, d) @ model.lm_head.weight.t()).float(), targets.reshape(-1), ignore_index=-100)
    manual2.backward()
    assert torch.allclose(hidden.grad, hidden2.grad, atol=1e-5)
    # ignore_index=None is the historical call (the trainer passes the kwarg
    # only under packed docs); with the kwarg and nothing ignored the masked
    # mean agrees to rounding
    clean = torch.randint(0, v, (2, 6))
    a = chunked_linear_cross_entropy(hidden.detach(), model.lm_head.weight, clean, chunk_size=4)
    a2 = chunked_linear_cross_entropy(hidden.detach(), model.lm_head.weight, clean, chunk_size=4, ignore_index=None)
    b = chunked_linear_cross_entropy(hidden.detach(), model.lm_head.weight, clean, chunk_size=4, ignore_index=-100)
    assert torch.equal(a, a2) and torch.allclose(a, b, atol=1e-6)
    # all rows ignored: finite zero loss, zero gradient
    h3 = torch.randn(1, 3, d, requires_grad=True)
    z = chunked_linear_cross_entropy(h3, model.lm_head.weight, torch.full((1, 3), -100), chunk_size=2, ignore_index=-100)
    assert float(z) == 0.0
    z.backward()
    assert torch.all(h3.grad == 0)
