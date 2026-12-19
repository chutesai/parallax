"""Native selection fails closed before the trainer constructs a model."""
from types import SimpleNamespace

import pytest
import torch
from mesh.model import eda_kernels as ek


@pytest.mark.parametrize('missing', ['tilelang', 'flash_qla', 'stages'])
def test_missing_native_runtime_refused(monkeypatch, missing):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *_: (12, 0))
    def load(name):
        if name == missing or missing == 'stages' and name.endswith('.chunk'):
            raise ImportError('test unavailable')
        return SimpleNamespace(chunk_eda=lambda: None, prepare_eda_metadata=lambda: None,
                               _backend=lambda backend, device: None)
    monkeypatch.setattr(ek.importlib, 'import_module', load)
    with pytest.raises(RuntimeError, match='flashqla_eda startup requires FlashQLA SM120 stages and tilelang'):
        ek.validate_flashqla_eda_runtime('cuda:0')


@pytest.mark.parametrize('capability', [(8, 0), (9, 0), (12, 1)])
def test_wrong_architecture_refused(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *_: capability)
    with pytest.raises(RuntimeError, match='requires SM120'):
        ek.validate_flashqla_eda_runtime('cuda:0')


def test_cpu_refused():
    with pytest.raises(RuntimeError, match='requires a CUDA SM120 device'):
        ek.validate_flashqla_eda_runtime('cpu')


def test_native_dispatch_is_explicit(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *_: (12, 0))
    calls = []
    module = SimpleNamespace(chunk_eda=lambda: None, prepare_eda_metadata=lambda: None,
                             _backend=lambda *args: calls.append(args))
    monkeypatch.setattr(ek.importlib, 'import_module', lambda name: module)
    ek.validate_flashqla_eda_runtime('cuda:0')
    assert calls == [('tilelang', torch.device('cuda:0'))]


@pytest.fixture(autouse=True)
def clear_native_module_cache():
    cached = ek._flashqla_module
    cached.cache_clear()
    yield
    cached.cache_clear()
