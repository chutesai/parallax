from __future__ import annotations

import pytest
import torch

from mesh.model.cpu_adamw_replay import fused_adamw_replay_


def _reference_replay(
    master: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    lrs: list[float],
    step: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    beta1, beta2 = betas
    for j, lr in enumerate(lrs):
        step_j = step + j + 1.0
        master.mul_(1.0 - lr * weight_decay)
        m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bias1 = 1.0 - beta1**step_j
        bias2 = 1.0 - beta2**step_j
        denom = v.sqrt().div_(bias2**0.5).add_(eps)
        master.addcdiv_(m, denom, value=-(lr / bias1))


@pytest.mark.parametrize("events", [1, 4, 10])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_fused_adamw_replay_matches_logical_events(
    events: int, weight_decay: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MESH_OFFLOAD_FUSED_REPLAY", "1")
    torch.manual_seed(17)
    shape = (64, 48)
    master = torch.randn(shape, dtype=torch.float32)
    m = torch.randn(shape, dtype=torch.float32).mul_(0.01)
    v = torch.rand(shape, dtype=torch.float32).mul_(0.01)
    grad = torch.randn(shape, dtype=torch.float32).mul_(0.01)
    lrs = torch.linspace(2.0e-4, 3.0e-4, events).tolist()
    kwargs = {
        "lrs": lrs,
        "step": 37.0,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": weight_decay,
    }

    expected = tuple(t.clone() for t in (master, m, v))
    _reference_replay(*expected, grad, **kwargs)

    actual = tuple(t.clone() for t in (master, m, v))
    assert fused_adamw_replay_(*actual, grad, **kwargs)

    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=3e-7)


def test_fused_adamw_replay_rejects_noncontiguous_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MESH_OFFLOAD_FUSED_REPLAY", "1")
    state = torch.zeros(8, 8, dtype=torch.float32).T
    grad = torch.zeros_like(state)
    assert not fused_adamw_replay_(
        state,
        state.clone().T,
        state.clone().T,
        grad,
        lrs=[1e-4],
        step=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
