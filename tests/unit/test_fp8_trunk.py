"""GPU contract tests; run pytest -q tests/unit/test_fp8_trunk.py on the fleet."""
import copy
import os
import sys
import types
import importlib.util

import pytest

torch = pytest.importorskip('torch')
from torch import nn
from torch.nn import functional as F

from mesh.model import fp8_trunk as trunk

GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
RECIPES = ('rowwise', 'rowwise_gw_hp', 'tensorwise', 'mxfp8')
gpu = pytest.mark.skipif(not GPU, reason='FP8 requires CUDA sm89 or newer')


@pytest.fixture(autouse=True)
def isolate_install_state(monkeypatch):
    # Installation freezes process-wide state; restore it between test cases.
    monkeypatch.setattr(trunk, '_ENABLED_FAMILIES', frozenset())
    monkeypatch.setattr(trunk, '_RECIPE_NAME', 'rowwise')
    monkeypatch.setattr(trunk, '_RECIPE_METADATA', {})
    for name in ('_MX_MM', '_FLOAT8_MM', '_HP_TO_FP8', '_AXISWISE_DIM',
                 '_SCALING_DISABLED', '_GEMM_ROLES', '_MX_TO', '_MX_DIM1'):
        monkeypatch.setattr(trunk, name, None)
    monkeypatch.setattr(trunk, '_COUNT_FALLBACKS', True)
    monkeypatch.setattr(trunk, 'FP8_CALLS', {})
    monkeypatch.setattr(trunk, 'FP8_FALLBACKS', 0)


def select(monkeypatch, recipe, family='attn'):
    if recipe == 'mxfp8' and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('native MXFP8 requires Blackwell')
    pytest.importorskip('torchao')
    monkeypatch.setenv('MESH_FP8_TRUNK_RECIPE', recipe)
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', family)
    trunk.install_fp8_trunk(nn.Identity())  # same eager setup as production


def check(actual, expected, tolerance=0.06):
    a, b = actual.float().flatten(), expected.float().flatten()
    assert (a - b).norm() / b.norm() <= tolerance
    assert F.cosine_similarity(a, b, dim=0) >= 0.998


def inputs(m, k, n):
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    x[:, ::257] *= 20
    w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * 0.02
    dy = torch.randn(m, n, device='cuda', dtype=torch.bfloat16)
    return x.requires_grad_(), w.requires_grad_(), dy


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
@pytest.mark.parametrize('shape', [(4096, 2048, 2048), (4096, 2048, 512),
                                  (4096, 512, 2048), (4096, 2048, 10496)])
def test_parity(monkeypatch, recipe, shape):
    select(monkeypatch, recipe)
    torch.manual_seed(71)
    x, w, dy = inputs(*shape)
    ref = F.linear(x, w)
    dx, dw = torch.autograd.grad(ref, (x, w), dy)
    out = trunk.fp8_linear(x, w, family='attn')
    ax, aw = torch.autograd.grad(out, (x, w), dy)
    assert out.dtype == torch.bfloat16
    check(out, ref)
    check(ax, dx)
    check(aw, dw, 0.01 if recipe == 'rowwise_gw_hp' else 0.06)


def small_stack():
    from mesh.model.attention import AttentionLayer
    from mesh.model.expert import ExpertMLP
    return nn.Sequential(AttentionLayer(32, 2, 1, 16, use_rope=False),
                         ExpertMLP(32, 64), nn.Linear(32, 32))


def test_off_bitwise(monkeypatch):
    monkeypatch.delenv('MESH_FP8_TRUNK_FAMILIES', raising=False)
    model = small_stack()
    other = copy.deepcopy(model)
    assert trunk.install_fp8_trunk(other) == {}
    x = torch.randn(1, 16, 32, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    a, b = model(x), other(z)
    assert torch.equal(a, b)
    a.sum().backward()
    b.sum().backward()
    assert torch.equal(x.grad, z.grad)
    for p, q in zip(model.parameters(), other.parameters()):
        assert torch.equal(p.grad, q.grad)


@gpu
def test_install_identity_and_muon(monkeypatch):
    select(monkeypatch, 'rowwise')
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', 'all')
    from mesh.model.config import MeshModelConfig
    from mesh.model.hybrid import MeshModel
    from mesh.optim.muon import build_muon_parameter_plan
    model = MeshModel(MeshModelConfig.tiny(), use_mamba_stub=True)
    params = {n: id(p) for n, p in model.named_parameters()}
    modules = {n: id(m) for n, m in model.named_modules()}
    before = build_muon_parameter_plan(model)
    summary = trunk.install_fp8_trunk(model)
    assert summary == trunk.install_fp8_trunk(model)
    after = build_muon_parameter_plan(model)
    assert before.summary() == after.summary()
    assert before.parameter_ids == after.parameter_ids
    assert [(s.name, s.units, s.category) for s in before.specs] == [(s.name, s.units, s.category) for s in after.specs]
    assert before.excluded == after.excluded
    assert params == {n: id(p) for n, p in model.named_parameters()}
    assert modules == {n: id(m) for n, m in model.named_modules()}
    for name, module in model.named_modules():
        if hasattr(module, '_mesh_fp8_trunk_family'):
            assert isinstance(module, nn.Linear)
            assert '.experts.' not in name and '.router.' not in name
    assert not hasattr(model.lm_head, '_mesh_fp8_trunk_family')


class LinearStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(64, 64, device='cuda', dtype=torch.bfloat16) * 0.02)

    def forward(self, x):
        return trunk.fp8_linear(trunk.fp8_linear(x, self.w, family='attn'), self.w, family='attn')


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
def test_compile(monkeypatch, recipe):
    select(monkeypatch, recipe)
    model = LinearStack()
    x = torch.randn(32, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    previous = trunk.FP8_FALLBACKS
    explanation = torch._dynamo.explain(model)(x)
    assert explanation.graph_break_count == 0, explanation.break_reasons
    compiled = torch.compile(model, backend='aot_eager', fullgraph=True)
    out = compiled(x)
    ref = model(x)
    assert trunk.FP8_FALLBACKS == previous
    torch.testing.assert_close(out, ref)
    actual = torch.autograd.grad(out.sum(), (x, model.w))
    expected = torch.autograd.grad(ref.sum(), (x, model.w))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
def test_cuda_graph(monkeypatch, recipe):
    select(monkeypatch, recipe)
    model = LinearStack()
    x = torch.randn(32, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            x.grad = None
            model(x).sum().backward()
    torch.cuda.current_stream().wait_stream(stream)
    model.zero_grad(set_to_none=True)
    x.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = model(x)
        out.sum().backward()
    with torch.no_grad():
        x.copy_(torch.randn_like(x))
        model.w.copy_(torch.randn_like(model.w) * 0.02)
    graph.replay()
    z = x.detach().clone().requires_grad_()
    reference = model(z)
    dx, dw = torch.autograd.grad(reference.sum(), (z, model.w))
    torch.testing.assert_close(out, reference)
    torch.testing.assert_close(x.grad, dx)
    torch.testing.assert_close(model.w.grad, dw)


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
def test_autocast_bias_shape_fallback(monkeypatch, recipe):
    select(monkeypatch, recipe)
    x, w, _ = inputs(32, 64, 64)
    bias = torch.randn(64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = trunk.fp8_linear(x.float().view(2, 16, 64), w, bias, family='latent')
    assert out.shape == (2, 16, 64) and out.dtype == torch.bfloat16
    out.sum().backward()
    assert bias.grad is not None
    previous = trunk.FP8_FALLBACKS
    a = trunk.fp8_linear(x[:17], w, bias, family='latent')
    assert torch.equal(a, F.linear(x[:17], w, bias))
    assert trunk.FP8_FALLBACKS == previous + 1


@gpu
@pytest.mark.parametrize('family', ['attn', 'msa', 'gdn2', 'latent', 'shared', 'lm_head'])
def test_wiring(monkeypatch, family):
    select(monkeypatch, 'rowwise')
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', family)
    from mesh.model.attention import AttentionLayer, MSAAttentionLayer
    from mesh.model.moe import MoELayer
    from mesh.model.gdn2 import GatedDeltaNet2Layer
    if family == 'attn':
        model = AttentionLayer(128, 1, 1, 128, use_rope=False)
        expected = 4
    elif family == 'msa':
        monkeypatch.setenv('MSA_FORCE_TORCH', '1')
        monkeypatch.setenv('MESH_MSA_KV_PRECISION', 'bf16')
        monkeypatch.setenv('MESH_REQUIRE_MSA_QSTAT', '0')
        model = MSAAttentionLayer(128, 1, 1, use_rope=False, sparse_topk=4)
        expected = 4
    elif family == 'gdn2':
        if not os.environ.get('GDN2_REPO_DIR'):
            pytest.skip('set GDN2_REPO_DIR for the pinned external backend')
        monkeypatch.setenv('MESH_REQUIRE_FAST_GDN2', '1')
        monkeypatch.setenv('GDN2_FUSED_PROJ', '1')
        model = GatedDeltaNet2Layer(128, 1, 128)
        expected = 2
    elif family in ('latent', 'shared'):
        model = MoELayer(128, 2, 1, 256, latent_dim=64)
        expected = 2
    else:
        model = nn.Linear(128, 128)
        expected = 0  # CCE/LM head deliberately excluded from installation
    model = model.to(device='cuda', dtype=torch.bfloat16)
    trunk.install_fp8_trunk(model)
    before = trunk.FP8_CALLS.get(family, 0)
    model(torch.randn(1, 128, 128, device='cuda', dtype=torch.bfloat16))
    assert trunk.FP8_CALLS.get(family, 0) - before == expected
    if family == 'gdn2':
        assert isinstance(sys.modules['lit_gpt.gdn2'].F, types.ModuleType)
        assert sys.modules['lit_gpt.gdn2'].F._mesh_fp8_projection
        assert not hasattr(model._fast_impl.f_proj[1], '_mesh_fp8_trunk_family')
        assert not hasattr(model._fast_impl.g_proj[1], '_mesh_fp8_trunk_family')


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
@pytest.mark.parametrize('scaled', [False, True])
def test_packed_msa_backward(monkeypatch, recipe, scaled):
    select(monkeypatch, recipe, 'msa')
    from mesh.model.attention import _Fp8PackedKvProjection, _Fp8ScaledPackedKvProjection
    x, k, dy = inputs(32, 128, 128)
    v = (torch.randn_like(k) * 0.02).requires_grad_()
    x = x.detach().view(1, 32, 128).requires_grad_()
    empty = x.new_empty(0)
    function = _Fp8ScaledPackedKvProjection if scaled else _Fp8PackedKvProjection
    previous = trunk.FP8_CALLS.get('msa', 0)
    fallbacks = trunk.FP8_FALLBACKS
    result = function.apply(x, k, v, empty, empty, 1, 128, False)
    assert trunk.FP8_CALLS.get('msa', 0) == previous + 2
    assert trunk.FP8_FALLBACKS == fallbacks
    dx, dk, dv = torch.autograd.grad(result[:2], (x, k, v), (dy.view(32, 1, 128), dy.view(32, 1, 128)))
    a = trunk.fp8_linear(x, k, family='msa')
    b = trunk.fp8_linear(x, v, family='msa')
    ex, ek, ev = torch.autograd.grad((a, b), (x, k, v), (dy.view_as(a), dy.view_as(b)))
    torch.testing.assert_close(dx, ex)
    torch.testing.assert_close(dk, ek)
    torch.testing.assert_close(dv, ev)
    # Preserve output-side casts and per-head scales exactly.
    raw = a.detach().reshape(32, 1, 128)
    raw_v = b.detach().reshape(32, 1, 128)
    if scaled:
        ka = raw.float().abs().amax(-1).clamp_min(1e-6)
        va = raw_v.float().abs().amax(0).clamp_min(1e-6)
        ku8 = (raw.float() * (448.0 / ka).unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
        vu8 = (raw_v.float() * (448.0 / va).unsqueeze(0)).to(torch.float8_e4m3fn).view(torch.uint8)
        assert torch.equal(result[2], ku8) and torch.equal(result[3], vu8)
        assert torch.equal(result[4], ka / 448.0) and torch.equal(result[5], va / 448.0)
    else:
        assert torch.equal(result[2], raw.to(torch.float8_e4m3fn).view(torch.uint8))
        assert torch.equal(result[3], raw_v.to(torch.float8_e4m3fn).view(torch.uint8))
    # Production compiles with fullgraph=False and already has graph breaks.
    # The first two outputs are uninitialized zero-stride gradient stubs,
    # not projected values. Only compare the number of breaks with MSA off.
    fn = lambda x, k, v: function.apply(x, k, v, empty, empty, 1, 128, False)
    with monkeypatch.context() as off:
        off.setattr(trunk, '_ENABLED_FAMILIES', frozenset())
        baseline = torch._dynamo.explain(fn)(x, k, v)
    enabled = torch._dynamo.explain(fn)(x, k, v)
    assert enabled.graph_break_count <= baseline.graph_break_count, (
        baseline.break_reasons, enabled.break_reasons)


@gpu
@pytest.mark.parametrize('compiled', [False, True])
def test_mxfp8_noncontiguous(monkeypatch, compiled):
    select(monkeypatch, 'mxfp8', 'msa')
    x = torch.randn(64, 32, device='cuda', dtype=torch.bfloat16).t().requires_grad_()
    w = (torch.randn(64, 64, device='cuda', dtype=torch.bfloat16) * 0.02).t().requires_grad_()
    dy = torch.randn(64, 32, device='cuda', dtype=torch.bfloat16).t()
    assert not x.is_contiguous() and not w.is_contiguous() and not dy.is_contiguous()
    fn = lambda x, w: trunk.msa_linear(x, w)
    if compiled:
        fn = torch.compile(fn, backend='aot_eager', fullgraph=True)
    previous = trunk.FP8_FALLBACKS
    out = fn(x, w)
    dx, dw = torch.autograd.grad(out, (x, w), dy)
    ref = trunk.msa_linear(x.contiguous(), w.contiguous())
    ex, ew = torch.autograd.grad(ref, (x, w), dy.contiguous())
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(dx, ex)
    torch.testing.assert_close(dw, ew)
    # Packed MSA delegates directly to the same backward and needs the copies too.
    mx, mw = trunk.msa_projection_grads(dy, x, w)
    torch.testing.assert_close(mx, ex)
    torch.testing.assert_close(mw, ew)
    assert trunk.FP8_FALLBACKS == previous


@gpu
@pytest.mark.parametrize('shape', [(32, 128, 64), (160, 256, 288), (256, 288, 160)])
@pytest.mark.parametrize('autocast_dtype', [torch.bfloat16, torch.float16])
def test_mxfp8_grads_native_layouts(monkeypatch, shape, autocast_dtype):
    # Cross 128-row and 4-scale-column boundaries with unequal M/K/N.
    # Compare directly to torchao, not our wrapper's shared backward helper.
    select(monkeypatch, 'mxfp8', 'msa')
    from torchao.prototype.mx_formats.mx_linear import mx_mm
    torch.manual_seed(74)
    x, w, dy = inputs(*shape)
    x, w = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    with torch.autocast('cuda', dtype=autocast_dtype):
        out = trunk.fp8_linear(x, w, family='msa')
    with torch.autocast('cuda', enabled=False):
        ref = mx_mm.apply(x.to(autocast_dtype).to(torch.bfloat16).contiguous(),
                          w.to(autocast_dtype).to(torch.bfloat16).contiguous(),
                          *trunk._RECIPE_METADATA['mxfp8']).to(autocast_dtype)
    # Backward runs outside autocast and the incoming cotangent is strided.
    dy = dy.to(autocast_dtype).t().contiguous().t()
    native = torch.autograd.grad(ref, (x, w), dy.contiguous())
    wrapped = torch.autograd.grad(out, (x, w), dy)
    packed = trunk.msa_projection_grads(dy, x, w, hp_dtype=autocast_dtype)
    torch.testing.assert_close(out, ref)
    for actual in (wrapped, packed):
        for a, b in zip(actual, native):
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize('hp_dtype', [torch.bfloat16, torch.float16])
def test_mxfp8_bf16_kernel_boundary(monkeypatch, hp_dtype):
    # Enforce torchao's bf16-only cast contract on CPU too. Use high precision
    # matmuls in place of MX kernels to isolate the autocast/storage boundary.
    class Bf16MM:
        @staticmethod
        def forward(ctx, x, w, *metadata):
            assert x.dtype == w.dtype == torch.bfloat16
            ctx.save_for_backward(x, w)
            return F.linear(x, w)

    def dim0(x, *args, **kwargs):
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        return x

    def dim1(x, *args):
        return dim0(x).t()

    monkeypatch.setattr(trunk, '_RECIPE_NAME', 'mxfp8')
    monkeypatch.setattr(trunk, '_ENABLED_FAMILIES', frozenset({'msa'}))
    monkeypatch.setattr(trunk, '_RECIPE_METADATA', {'mxfp8': (None,) * 9})
    monkeypatch.setattr(trunk, '_MX_MM', Bf16MM)
    monkeypatch.setattr(trunk, '_MX_TO', dim0)
    monkeypatch.setattr(trunk, '_MX_DIM1', dim1)
    monkeypatch.setattr(trunk, '_hp_dtype', lambda: hp_dtype)
    x = torch.randn(32, 64, requires_grad=True)
    w = torch.randn(96, 64, requires_grad=True)
    dy = torch.randn(96, 32, dtype=hp_dtype).t()
    out = trunk.fp8_linear(x, w, family='msa')
    ref = F.linear(x.to(hp_dtype).to(torch.bfloat16),
                   w.to(hp_dtype).to(torch.bfloat16)).to(hp_dtype)
    assert out.dtype == hp_dtype
    torch.testing.assert_close(out, ref)
    expected = torch.autograd.grad(ref, (x, w), dy)
    wrapped = torch.autograd.grad(out, (x, w), dy)
    packed = trunk.msa_projection_grads(dy, x, w, hp_dtype=hp_dtype)
    for actual in (wrapped, packed):
        for a, b in zip(actual, expected):
            # Grads are fp32 but both paths accumulate bf16 matmuls in different
            # orders, so a 1-bf16-ulp gap (e.g. abs 0.03125) is legitimate.
            torch.testing.assert_close(a, b, rtol=1.6e-2, atol=1e-5)


def test_install_freezes_environment(monkeypatch):
    # Exercise installation without requiring CUDA or importing torchao.
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', 'msa,gdn2')
    monkeypatch.setenv('MESH_FP8_TRUNK_RECIPE', 'rowwise')
    calls = []
    metadata = (object(), object())
    monkeypatch.setattr(trunk, '_recipe', lambda name: calls.append(name) or metadata)
    trunk.install_fp8_trunk(nn.Identity())
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', 'invalid')
    monkeypatch.setenv('MESH_FP8_TRUNK_RECIPE', 'invalid')
    assert trunk.installed_family_enabled('msa')
    assert trunk.installed_family_enabled('gdn2')
    assert not trunk.installed_family_enabled('attn')
    assert trunk._RECIPE_NAME == 'rowwise'
    assert trunk._RECIPE_METADATA['rowwise'] is metadata
    # Unaligned inputs take the real fallback, without consulting the new env.
    x, w = torch.randn(17, 8), torch.randn(4, 8)
    for out in (trunk.fp8_linear(x, w, family='attn'), trunk.msa_linear(x, w)):
        torch.testing.assert_close(out, F.linear(x, w), rtol=0, atol=0)
    assert calls == ['rowwise']


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
@pytest.mark.parametrize('autocast_dtype', [None, torch.bfloat16, torch.float16])
def test_projection_grads_recipe_parity(monkeypatch, recipe, autocast_dtype):
    select(monkeypatch, recipe, 'msa')
    torch.manual_seed(73)
    x, w, dy = inputs(64, 128, 64)
    # Exercise casts back to parameter storage dtype as well.
    x, w = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    with torch.autocast('cuda', dtype=autocast_dtype or torch.bfloat16,
                        enabled=autocast_dtype is not None):
        out = trunk.fp8_linear(x, w, family='msa')
        assert out.dtype == (autocast_dtype or torch.bfloat16)
        expected = torch.autograd.grad(out, (x, w), dy.to(out.dtype))
        actual = trunk.msa_projection_grads(dy.to(out.dtype), x, w)
    for a, b in zip(actual, expected):
        check(a, b, tolerance=1e-3)
    if recipe == 'mxfp8':
        # Independent torchao autograd reference: the contiguous wrapper also
        # uses our explicit backward, so testing that alone would be circular.
        from torchao.prototype.mx_formats.mx_linear import mx_mm
        hp = autocast_dtype or torch.bfloat16
        ref = mx_mm.apply(x.to(hp).to(torch.bfloat16).contiguous(),
                          w.to(hp).to(torch.bfloat16).contiguous(),
                          *trunk._RECIPE_METADATA[recipe]).to(hp)
        native = torch.autograd.grad(ref, (x, w), dy.to(hp).contiguous())
        for a, b in zip(actual, native):
            check(a, b, tolerance=1e-3)


def proxy_module(monkeypatch, tmp_path):
    path = tmp_path / 'gdn2.py'
    path.write_text('import torch.nn.functional as F\n'
                    'def forward(hidden_states, weight):\n'
                    '    return F.softplus(F.silu(F.linear(hidden_states, weight)))\n')
    spec = importlib.util.spec_from_file_location('lit_gpt.gdn2', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'lit_gpt.gdn2', module)
    spec.loader.exec_module(module)
    return module


def test_gdn2_proxy_fullgraph(monkeypatch, tmp_path):
    from mesh.model.gdn2 import install_fp8_projection_proxy
    module = proxy_module(monkeypatch, tmp_path)
    monkeypatch.setenv('GDN2_FUSED_PROJ', '1')
    monkeypatch.setattr(trunk, '_ENABLED_FAMILIES', frozenset({'gdn2'}))
    install_fp8_projection_proxy()
    functional = module.F
    assert isinstance(functional, types.ModuleType)
    assert functional.silu is F.silu and functional.softplus is F.softplus
    install_fp8_projection_proxy()
    assert module.F is functional
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', '')
    x, w = torch.randn(17, 32, requires_grad=True), torch.randn(32, 32, requires_grad=True)
    reference = F.softplus(F.silu(F.linear(x, w)))
    compiled = torch.compile(module.forward, backend='aot_eager', fullgraph=True)
    previous = trunk.FP8_FALLBACKS
    actual = compiled(x, w)
    torch.testing.assert_close(actual, reference)
    assert trunk.FP8_FALLBACKS == previous
    for a, b in zip(torch.autograd.grad(actual.sum(), (x, w)),
                    torch.autograd.grad(reference.sum(), (x, w))):
        torch.testing.assert_close(a, b)
    module.forward(x, w)
    assert trunk.FP8_FALLBACKS == previous + 1
    monkeypatch.setattr(trunk, '_COUNT_FALLBACKS', False)
    module.forward(x, w)
    assert trunk.FP8_FALLBACKS == previous + 1


def test_gdn2_unfused_keeps_functional(monkeypatch, tmp_path):
    from mesh.model.gdn2 import install_fp8_projection_proxy
    module = proxy_module(monkeypatch, tmp_path)
    monkeypatch.setenv('GDN2_FUSED_PROJ', '0')
    install_fp8_projection_proxy()
    assert module.F is F


@pytest.mark.parametrize('recipe,dimension', [('rowwise', 24), ('mxfp8', 48)])
def test_install_rejects_misaligned_weight(monkeypatch, recipe, dimension):
    from mesh.model.attention import AttentionLayer
    monkeypatch.setenv('MESH_FP8_TRUNK_FAMILIES', 'attn')
    monkeypatch.setenv('MESH_FP8_TRUNK_RECIPE', recipe)
    monkeypatch.setattr(trunk, '_recipe', lambda name: (object(), object()))
    model = AttentionLayer(dimension, 1, 1, dimension, use_rope=False)
    with pytest.raises(ValueError, match='must be multiples'):
        trunk.install_fp8_trunk(model)
    assert not trunk.installed_family_enabled('attn')
    assert not hasattr(model.q_proj, '_mesh_fp8_trunk_family')


@gpu
@pytest.mark.parametrize('recipe', RECIPES)
@pytest.mark.parametrize('scaled', [False, True])
def test_packed_msa_preserves_autocast_dtype(monkeypatch, recipe, scaled):
    select(monkeypatch, recipe, 'msa')
    from mesh.model.attention import _Fp8PackedKvProjection, _Fp8ScaledPackedKvProjection
    x, k, dy = inputs(32, 128, 128)
    x = x.detach().float().view(1, 32, 128).requires_grad_()
    k = k.detach().float().requires_grad_()
    v = (torch.randn_like(k) * 0.02).requires_grad_()
    empty = x.new_empty(0)
    function = _Fp8ScaledPackedKvProjection if scaled else _Fp8PackedKvProjection
    with torch.autocast('cuda', dtype=torch.float16):
        out = function.apply(x, k, v, empty, empty, 1, 128, False)[:2]
        reference = (trunk.fp8_linear(x, k, family='msa'),
                     trunk.fp8_linear(x, v, family='msa'))
    # Backward runs after autocast exits, as it does in a training loop.
    actual = torch.autograd.grad(out, (x, k, v),
                                 (dy.view(32, 1, 128), dy.view(32, 1, 128)))
    expected = torch.autograd.grad(reference, (x, k, v),
                                   (dy.view_as(reference[0]), dy.view_as(reference[1])))
    for a, b in zip(actual, expected):
        check(a, b, tolerance=1e-3)
