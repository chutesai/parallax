from __future__ import annotations

import torch

from mesh.model.moe import scale_input_gradient


def test_scale_input_gradient_changes_only_input_gradient() -> None:
    x = torch.tensor([[1.0, -2.0]], requires_grad=True)
    weight = torch.tensor([[3.0], [4.0]], requires_grad=True)

    (scale_input_gradient(x, 8.0) @ weight).sum().backward()

    torch.testing.assert_close(x.grad, torch.tensor([[24.0, 32.0]]))
    torch.testing.assert_close(weight.grad, torch.tensor([[1.0], [-2.0]]))


def test_scale_input_gradient_identity_at_one() -> None:
    x = torch.tensor([2.0], requires_grad=True)
    y = scale_input_gradient(x, 1.0)

    assert y is x
