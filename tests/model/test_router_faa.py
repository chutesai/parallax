import contextlib
import copy

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from mesh.model.router import SigmoidRouter
from mesh.model.recompute_guard import recomputing


def router(**kw):
    r = SigmoidRouter(4, 5, 2, **kw)
    r.faa_owned = True
    return r


def test_layout_install_exactness_and_storage():
    r = router()
    assert list(r.faa_parameters()) == ['gate.weight', 'expert_bias']
    layout = r.faa_layout()
    assert len(layout['sha256']) == 64
    assert layout == copy.deepcopy(r).faa_layout()
    assert layout != r.to(torch.bfloat16).faa_layout()
    params = r.faa_parameters()
    ptrs = {n: p.data_ptr() for n, p in params.items()}
    weights = {n: torch.randn_like(p) for n, p in params.items()}
    r.install_faa_bundle(weights, 4)
    for n, p in r.faa_parameters().items():
        assert p is params[n] and p.data_ptr() == ptrs[n]
        assert torch.equal(p, weights[n])
    assert r.faa_version == 4
    bad = dict(weights, expert_bias=torch.ones(6))
    with pytest.raises(ValueError):
        r.install_faa_bundle(bad, 5)
    assert r.faa_version == 4
    assert torch.equal(r.gate.weight, weights['gate.weight'])
    with pytest.raises(ValueError):
        r.install_faa_bundle(weights, 3)
    nonlinear = SigmoidRouter(4, 5, 2, router_type='factorized_linear')
    with pytest.raises(ValueError, match='linear'):
        nonlinear.faa_parameters()
    with pytest.raises(ValueError, match='linear'):
        nonlinear.faa_owned = True


def test_bias_ownership_and_quantile_noop():
    r = router(load_balancing='quantile')
    bias, beta = r.expert_bias.clone(), r.qb_beta.clone()
    r.adjust_bias(torch.ones(5), 10.)
    r.apply_quantile_balance_target(torch.ones(5))
    r(torch.randn(3, 4), min_owned_selections=2)
    assert torch.equal(r.expert_bias, bias)
    assert torch.equal(r.qb_beta, beta)
    assert r.qb_beta_count == 0
    r = router()
    r.faa_owned = False
    r.adjust_bias(torch.ones(5), 1.)
    assert torch.count_nonzero(r.expert_bias) == 5


def test_fp32_sigmoid_normalization_and_tied_order_under_autocast():
    r = router().to(torch.bfloat16)
    with torch.no_grad():
        r.gate.weight.zero_()
        r.gate.weight[3].fill_(.01)
    x = torch.ones(7, 4, dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        ids, w, logits = r(x, min_owned_selections=2)
    assert logits.dtype == torch.float32 and w.dtype == x.dtype
    assert ids.tolist() == [[3, 0]] * 7
    expected = torch.nn.functional.linear(x.float(), r.gate.weight.float())
    s = expected.sigmoid().gather(1, ids)
    expected_w = (s / s.sum(-1, keepdim=True)).to(x.dtype)
    assert torch.equal(logits, expected)
    assert torch.equal(w, expected_w)
    assert torch.equal(ids, r(x)[0])


def test_recording_matches_explicit_masked_sums():
    torch.manual_seed(9)
    r = router()
    r.set_faa_recording(True)
    x = torch.randn(2, 3, 4)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    r.set_faa_token_mask(mask)
    ids, weights, logits = r(x)
    valid = mask.flatten()
    s = logits.detach().sigmoid()
    assert r.faa_T == 4
    torch.testing.assert_close(r.faa_F, s[valid].sum(0))
    indicator = torch.zeros_like(logits, dtype=torch.int64).scatter_(1, ids, 1)
    assert torch.equal(r.faa_C, indicator[valid].sum(0))
    entropy = -(weights.detach() * weights.detach().clamp_min(1e-8).log()).sum(-1)
    torch.testing.assert_close(r.faa_Q, torch.stack((entropy[valid].sum(), s[valid].max(-1).values.sum())))
    assert not hasattr(r, 'faa_H')
    r.clear_faa_recording()
    assert r.faa_T == 0 and torch.count_nonzero(r.faa_C) == 0


def test_checkpoint_recompute_captures_original_exactly_once():
    r = router()
    r.set_faa_recording(True)
    x = torch.randn(6, 4, requires_grad=True)
    def forward(x):
        _, weights, _ = r(x)
        return weights[:, 0].square().sum()
    loss = checkpoint(forward, x, use_reentrant=False,
                      context_fn=lambda: (contextlib.nullcontext(), recomputing()))
    before = {k: getattr(r, 'faa_' + k).clone() for k in ('T', 'F', 'C', 'Q')}
    loss.backward()
    for k, expected in before.items():
        assert torch.equal(getattr(r, 'faa_' + k), expected)
    assert r.faa_T == 6 and r.gate.weight.grad is not None


def test_disabled_recording_refuses_and_bf16_off_path_bit_identical(monkeypatch):
    monkeypatch.setenv('MESH_ROUTER_FAA', '0')
    torch.manual_seed(10)
    r = SigmoidRouter(4, 5, 2).to(torch.bfloat16)
    assert not r.faa_owned
    with pytest.raises(ValueError, match='ownership'):
        r.set_faa_recording(True)
    x = torch.randn(8, 4, dtype=torch.bfloat16)
    # Pre-FAA arithmetic: sigmoid and normalization in the input's bf16.
    logits = r.gate(x)
    ids = (logits + r.expert_bias).topk(3, dim=-1).indices[:, :2]
    selected = logits.sigmoid().gather(1, ids)
    expected = selected / selected.sum(-1, keepdim=True).clamp_min(1e-6)
    before = r(x)
    r.faa_parameters()
    r.faa_layout()
    r.faa_owned = True
    r.set_faa_recording(True)
    r.set_faa_token_mask(torch.zeros(8, dtype=torch.bool))
    r.clear_faa_recording()
    r.faa_owned = False
    after = r(x)
    assert logits.dtype == selected.dtype == expected.dtype == torch.bfloat16
    for old, new, reference in zip(before, after, (ids, expected, logits)):
        assert torch.equal(old, reference)
        assert torch.equal(new, reference)
    assert not r.faa_owned and r.faa_T == 0


def test_faa_construction_preserves_fp32_bias_with_bf16_default(monkeypatch):
    monkeypatch.setenv('MESH_ROUTER_FAA', '1')
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        r = SigmoidRouter(4, 5, 2)
        assert r.gate.weight.dtype == torch.bfloat16
        assert r.expert_bias.dtype == torch.float32
    finally:
        torch.set_default_dtype(original)


def test_compiled_recording_and_install_keep_storage():
    r = router()
    r.set_faa_recording(True)
    compiled = torch.compile(r, backend='aot_eager', fullgraph=True)
    x = torch.randn(6, 4, requires_grad=True)
    ids, weights, _ = compiled(x)
    weights[:, 0].sum().backward()
    assert r.faa_T == 6
    ptr = r.gate.weight.data_ptr()
    r.install_faa_bundle({'gate.weight': torch.zeros_like(r.gate.weight),
                          'expert_bias': torch.zeros_like(r.expert_bias)}, 0)
    ids, weights, _ = compiled(x)
    assert ids.tolist() == [[0, 1]] * 6
    assert r.faa_T == 12 and r.gate.weight.data_ptr() == ptr
