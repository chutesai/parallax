"""Leader-exact indexer bundle (51f5 post-mortem R3).

Pins: (1) pack/unpack round-trips every factor exactly, with a torch-free
header and a checksum that catches tampering; (2) install writes the ACTIVE
selection factors and leaves the trainable shadow alone unless asked to
reset it; (3) in bundle mode, block selection reads the installed factors
while the aux loss trains the shadow (grads land on the params, the active
buffers never change); (4) a bundle for a different geometry is refused
before any layer is touched.
"""
from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from mesh.model.attention import MSAAttentionLayer
from mesh.runtime import indexer_bundle as ib


class _Tiny(nn.Module):
    def __init__(self, d_model=32, layers=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(
            MSAAttentionLayer(
                d_model=d_model, n_q_heads=2, n_kv_heads=1, head_dim=128,
                max_seq_len=128, sparse_topk=4, index_loss_weight=0.01,
                index_warmup_steps=0,
            )
            for _ in range(layers)
        )


def _factors(model):
    return {
        f"{p}.{n}": getattr(m, n).weight.detach().clone()
        for p, m in ib.indexer_layers(model) for n in ib.FACTOR_NAMES
    }


def _active(model):
    return {
        f"{p}.{n}": getattr(m, f"{n}_active").detach().clone()
        for p, m in ib.indexer_layers(model) for n in ib.FACTOR_NAMES
    }


def test_pack_unpack_roundtrip_and_torch_free_header():
    src = _Tiny(seed=1)
    payload = ib.pack_bundle(src, step=1234, term=7)
    header, off = ib.parse_header(payload)
    assert header["schema"] == ib.SCHEMA and header["step"] == 1234 and header["term"] == 7
    assert len(header["entries"]) == 2 * len(ib.FACTOR_NAMES)
    header2, tensors = ib.unpack_bundle(payload)
    assert header2 == header
    for name, want in _factors(src).items():
        assert torch.equal(tensors[f"{name}.weight"], want)
    bad = bytearray(payload)
    bad[-1] ^= 0x5A
    with pytest.raises(ib.IndexerBundleError, match="checksum"):
        ib.unpack_bundle(bytes(bad))


def test_install_writes_active_and_optionally_resets_shadow():
    src = _Tiny(seed=1)
    dst = _Tiny(seed=2)
    before_shadow = _factors(dst)
    payload = ib.pack_bundle(src, step=10, term=1)
    header = ib.install_bundle(dst, payload, reset_shadow=False)
    assert header["term"] == 1
    for name, want in _factors(src).items():
        assert torch.equal(_active(dst)[name], want)
    for name, was in before_shadow.items():
        assert torch.equal(_factors(dst)[name], was), "shadow must be untouched"
    ib.install_bundle(dst, payload, reset_shadow=True)
    for name, want in _factors(src).items():
        assert torch.equal(_factors(dst)[name], want), "reset_shadow copies the bundle into the params"


def test_bundle_mode_selects_with_installed_factors_and_trains_shadow(monkeypatch):
    monkeypatch.setenv("MSA_FORCE_TORCH", "1")
    leader = _Tiny(seed=1)
    follower = _Tiny(seed=2)
    # Four full blocks: the CPU reference scorer pads to block_size
    # (production sequences are block multiples) and a single block makes
    # the block distribution trivial (zero aux gradient).
    x = torch.randn(1, 512, 32)
    for m in follower.layers:
        m.set_indexer_bundle_mode(True)
    # Before any install the active copy is the follower's own params.
    lyr = follower.layers[0]
    q_act, k_act = lyr._index_projections(x)
    q_sh, k_sh = lyr._index_projections(x, shadow=True)
    assert torch.equal(q_act, q_sh) and torch.equal(k_act, k_sh)
    ib.install_bundle(follower, ib.pack_bundle(leader, step=5, term=1), reset_shadow=False)
    q_act, k_act = lyr._index_projections(x)
    q_lead, k_lead = leader.layers[0]._index_projections(x, shadow=True)
    assert torch.allclose(q_act, q_lead) and torch.allclose(k_act, k_lead)
    q_sh2, _ = lyr._index_projections(x, shadow=True)
    assert not torch.allclose(q_sh2, q_lead), "shadow still the follower's own params"
    # Aux loss trains the shadow: grads on params, active buffers untouched.
    lyr.train()
    lyr.set_training_step(1)
    active_before = _active(follower)
    lyr(x)
    assert lyr.last_aux_loss is not None and lyr.last_aux_loss.requires_grad
    lyr.last_aux_loss.backward()
    assert lyr.index_q_down.weight.grad is not None
    assert lyr.index_q_down.weight.grad.abs().sum() > 0
    for name, was in active_before.items():
        assert torch.equal(_active(follower)[name], was)
    assert not hasattr(lyr.index_q_down_active, "grad") or lyr.index_q_down_active.grad is None


def test_geometry_mismatch_is_refused_before_any_copy():
    src = _Tiny(d_model=32, seed=1)
    dst = _Tiny(d_model=48, seed=2)
    before = _active(dst)
    with pytest.raises(ib.IndexerBundleError, match="shape"):
        ib.install_bundle(dst, ib.pack_bundle(src, step=1, term=1), reset_shadow=True)
    for name, was in before.items():
        assert torch.equal(_active(dst)[name], was)
