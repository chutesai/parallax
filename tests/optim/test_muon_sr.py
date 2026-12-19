import copy

import pytest
import torch
from torch import nn

from mesh.optim.muon import HybridMuonAdamW, build_muon_parameter_plan
from mesh.optim.muon_sr import sr_writeback_


@pytest.mark.parametrize('target', [.123456, -.123456, .99998, -1.00002, .0000123456])
def test_unbiased_many_elements(target):
    w = torch.zeros(512, 512, dtype=torch.bfloat16)
    u = torch.full_like(w, -target, dtype=torch.float32)
    sr_writeback_(w, u, lr=1., wd=0., scale=1., step=17, name='test')
    # Six standard errors of the enclosing bf16 interval, with a fp32 floor.
    gap = abs(target) / 128
    assert abs(w.float().mean().item() - target) < 6 * gap / w.numel() ** .5 + 1e-9


def test_decay_is_applied_at_sealed_lr():
    w = torch.ones(1024, 1024, dtype=torch.bfloat16)
    sr_writeback_(w, torch.zeros_like(w), lr=2e-4, wd=.1, scale=1., step=0, name='decay')
    assert w.float().mean().item() == pytest.approx(1 - 2e-5, abs=1e-6)
    assert (w < 1).any()


def _run(monkeypatch, enabled, telemetry=0):
    if enabled is None:
        monkeypatch.delenv('MESH_MUON_SR_WRITEBACK', raising=False)
    else:
        monkeypatch.setenv('MESH_MUON_SR_WRITEBACK', enabled)
    torch.manual_seed(77)
    model = nn.Sequential(nn.Linear(32, 32, bias=False)).to(torch.bfloat16)
    opt = HybridMuonAdamW([{'params': list(model.parameters()), 'weight_decay': .1}],
        plan=build_muon_parameter_plan(model), lr=2e-4, muon_telemetry_every=telemetry,
        muon_momentum_dtype='fp32', adamw_backend='torch')
    parameter = model[0].weight
    before_version = parameter._version
    for step in range(3):
        parameter.grad = torch.randn_like(parameter)
        opt.step()
    assert parameter._version > before_version
    return parameter.detach().clone(), copy.deepcopy(opt.muon.state[parameter]), opt.metrics()


def test_determinism_and_no_extra_persistent_state(monkeypatch):
    a, state_a, metrics = _run(monkeypatch, '1', 1)
    b, state_b, _ = _run(monkeypatch, '1', 1)
    assert torch.equal(a, b)
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key])
    _, legacy, _ = _run(monkeypatch, '0')
    assert {k: v.shape for k, v in legacy.items()} == {k: v.shape for k, v in state_a.items()}
    assert metrics['optimizer_muon_telemetry_collected'] == 1


def test_off_legacy_bytes_and_telemetry_does_not_change_updates(monkeypatch):
    a, _, _ = _run(monkeypatch, None)
    b, _, _ = _run(monkeypatch, '0', 1)
    assert torch.equal(a, b)


def test_element_index_is_independent_of_unit_splitting():
    w = torch.ones(64, 64, dtype=torch.bfloat16)
    split = w.clone()
    u = torch.full_like(w, .001)
    kw = dict(lr=.02, wd=.1, scale=1., step=4, name='same')
    sr_writeback_(w, u, **kw)
    for start in range(0, 64, 8):
        sr_writeback_(split[start:start + 8], u[start:start + 8], element_offset=start * 64, **kw)
    assert torch.equal(w, split)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA qualification gate')
def test_cuda_matches_cpu_and_invalidates_cache():
    w = torch.ones(128, 128, dtype=torch.bfloat16)
    u = torch.linspace(-.01, .01, w.numel()).reshape_as(w)
    gpu, update = w.cuda(), u.cuda()
    kw = dict(lr=2e-4, wd=.1, scale=.2, name='cuda')
    version = gpu._version
    sr_writeback_(gpu, update, step=torch.tensor(8, device='cuda'), **kw)
    sr_writeback_(w, u, step=8, **kw)
    assert torch.equal(w, gpu.cpu())
    assert gpu._version > version


def test_integrated_optimizer_decay_and_replay(monkeypatch):
    monkeypatch.setenv('MESH_MUON_SR_WRITEBACK', '1')
    model = nn.Sequential(nn.Linear(256, 64, bias=False)).to(torch.bfloat16)
    model[0].weight.data.fill_(1)
    replay = copy.deepcopy(model)
    def optimizer(m):
        return HybridMuonAdamW([{'params': list(m.parameters()), 'weight_decay': .1}],
            plan=build_muon_parameter_plan(m), lr=2e-4, muon_telemetry_every=0,
            muon_momentum_dtype='fp32', adamw_backend='torch')
    opt, rep = optimizer(model), optimizer(replay)
    for _ in range(3):
        model[0].weight.grad = torch.zeros_like(model[0].weight)
        opt.step()
    rep.muon.replay_window({replay[0].weight: torch.zeros_like(replay[0].weight)},
                           learning_rates=[2e-4] * 3)
    assert torch.equal(model[0].weight, replay[0].weight)
    assert model[0].weight.float().mean().item() == pytest.approx(1 - 6e-5, abs=1.5e-5)


# --- review B2: the CUDA kernel must not specialize on lr / wd / scale / seed / element offset ---------------

class _FakeTL:
    """Minimal stand-in for triton.language: only what the kernel's signature and the launcher touch."""
    class constexpr:  # noqa: N801 - mirrors triton.language.constexpr
        pass


class _FakeTriton:
    """Records what a real Triton would specialize on: every constexpr value, plus (==1, %16) of any
    integer argument NOT listed in do_not_specialize, plus tensor dtype / 16-byte pointer alignment."""

    language = _FakeTL   # `import triton.language as tl` binds through the package attribute

    def __init__(self):
        self.compiles = set()
        self.launches = 0

    def jit(self, fn=None, *, do_not_specialize=()):
        fake = self

        def wrap(fn):
            import inspect
            signature = inspect.signature(fn)
            names = list(signature.parameters)
            constexpr = {n for n, p in signature.parameters.items() if p.annotation is _FakeTL.constexpr}
            skip = set(do_not_specialize or ())

            class Kernel:
                def __getitem__(self, grid):
                    def launch(*args, **kw):
                        key = []
                        for name, value in zip(names, args):
                            if name in constexpr:
                                key.append((name, value))
                            elif torch.is_tensor(value):
                                key.append((name, str(value.dtype), value.data_ptr() % 16 == 0))
                            elif isinstance(value, int) and name not in skip:
                                key.append((name, value == 1, value % 16 == 0))
                        fake.compiles.add(tuple(key))
                        fake.launches += 1
                    return launch
            return Kernel()
        return wrap(fn) if fn is not None else wrap

    @staticmethod
    def cdiv(a, b):
        return -(-a // b)


def test_cuda_kernel_compile_count_is_constant_across_lr_seed_and_offset(monkeypatch):
    import importlib
    import sys
    fake = _FakeTriton()
    monkeypatch.setitem(sys.modules, 'triton', fake)
    monkeypatch.setitem(sys.modules, 'triton.language', _FakeTL)
    sys.modules.pop('mesh.optim.muon_sr_cuda', None)
    try:
        cuda = importlib.import_module('mesh.optim.muon_sr_cuda')
        w = torch.ones(64, 64, dtype=torch.bfloat16)
        u = torch.zeros_like(w, dtype=torch.float32)
        step = torch.zeros((), dtype=torch.int64)
        for i, lr in enumerate([2e-4 * (1 - k / 2048) for k in range(64)]):
            cuda.writeback(w, u, lr, 0.1 if i % 2 else 0.0, 0.2 * (1 + i), step, seed=(1 << 31) + 977 * i,
                           element_offset=64 * 64 * i, step_offset=1 + (i % 3))
        assert fake.launches == 64
        assert len(fake.compiles) == 1, fake.compiles      # one compile per dtype / shape class
        cuda.writeback(w[:32], u[:32], 2e-4, 0.1, 0.2, step, seed=1, element_offset=0, step_offset=1)
        assert len(fake.compiles) == 2                     # a new shape class is a new compile, nothing else is
        assert set(cuda.RUNTIME_INTS) == {'seed', 'element_offset', 'step_offset'}
    finally:
        sys.modules.pop('mesh.optim.muon_sr_cuda', None)


def test_noise_hash_is_32bit_exact_for_large_seeds_and_indices():
    from mesh.optim.muon_sr import _noise
    idx = torch.tensor([0, 1, 2**31, 2**32 + 5, 2**40 + 7], dtype=torch.int64)
    a = _noise(idx, 0xFFFFFFFF, 2**33 + 3)
    b = _noise(idx & 0xFFFFFFFF, 0xFFFFFFFF, (2**33 + 3) & 0xFFFFFFFF)
    assert torch.equal(a, b) and int(a.max()) < 65536 and int(a.min()) >= 0
    # the same value the masked-int64 reference computes by hand for index 0 (regression pin)
    reference = [0]
    x = (0 ^ 0xFFFFFFFF ^ (((2**33 + 3) & 0xFFFFFFFF) * 0x9E3779B9 & 0xFFFFFFFF)) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    reference[0] = (x ^ (x >> 16)) & 0xFFFF
    assert int(a[0]) == reference[0]
