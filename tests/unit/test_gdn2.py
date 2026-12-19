from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mesh.model.gdn2 import (
    _FORCE_GDN2_RECOMPUTE,
    _install_disable_recompute,
)


def _fake_module():
    def chunk_gdn2(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        *,
        disable_recompute: bool = False,
    ) -> bool:
        del q, k, v, g
        return disable_recompute

    return SimpleNamespace(chunk_gdn2=chunk_gdn2)


def _inputs(seq_len: int) -> tuple[torch.Tensor, ...]:
    value = torch.zeros(1, seq_len, 1, 1)
    return value, value, value, value


def test_disable_recompute_is_selected_by_sequence_length(monkeypatch) -> None:
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE", "1")
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN", "8192")
    module = _fake_module()

    _install_disable_recompute(module)

    assert module.chunk_gdn2(*_inputs(4096)) is True
    assert module.chunk_gdn2(*_inputs(32768)) is False
    assert (
        module.chunk_gdn2(
            *_inputs(4096),
            disable_recompute=False,
        )
        is False
    )


def test_zero_threshold_preserves_always_save_policy(monkeypatch) -> None:
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE", "1")
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN", "0")
    module = _fake_module()

    _install_disable_recompute(module)

    assert module.chunk_gdn2(*_inputs(131072)) is True


def test_selected_instance_can_override_always_save_policy(monkeypatch) -> None:
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE", "1")
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN", "0")
    module = _fake_module()
    _install_disable_recompute(module)

    token = _FORCE_GDN2_RECOMPUTE.set(True)
    try:
        assert module.chunk_gdn2(*_inputs(4096)) is False
        assert (
            module.chunk_gdn2(
                *_inputs(4096),
                disable_recompute=True,
            )
            is False
        )
    finally:
        _FORCE_GDN2_RECOMPUTE.reset(token)


def test_disable_recompute_policy_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE", "0")
    module = _fake_module()
    original = module.chunk_gdn2

    _install_disable_recompute(module)

    assert module.chunk_gdn2 is original
    assert module.chunk_gdn2(*_inputs(4096)) is False


def test_negative_disable_recompute_threshold_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE", "1")
    monkeypatch.setenv("MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN", "-1")

    with pytest.raises(ValueError, match="must be non-negative"):
        _install_disable_recompute(_fake_module())
