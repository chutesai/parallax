import torch

from mesh.model.moe import MoELayer


def _layer() -> MoELayer:
    torch.manual_seed(17)
    layer = MoELayer(
        d_model=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        n_shared_experts=0,
        latent_dim=16,
        expert_ternary=True,
    ).to(dtype=torch.bfloat16)
    for expert in layer.experts:
        assert expert is not None
        expert.requires_grad_(False)
    return layer


def test_frozen_grouped_matches_reference_forward_and_backward(monkeypatch) -> None:
    reference = _layer()
    grouped = _layer()
    torch.manual_seed(23)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    monkeypatch.setenv("MESH_FROZEN_EXPERT_GROUPED", "0")
    x_reference = x.clone().requires_grad_(True)
    output_reference = reference(x_reference)
    output_reference.float().square().mean().backward()

    monkeypatch.setenv("MESH_FROZEN_EXPERT_GROUPED", "1")
    x_grouped = x.clone().requires_grad_(True)
    output_grouped = grouped(x_grouped)
    output_grouped.float().square().mean().backward()

    assert torch.allclose(output_reference, output_grouped, rtol=0.03, atol=0.02)
    assert torch.allclose(x_reference.grad, x_grouped.grad, rtol=0.05, atol=0.02)

    reference_params = dict(reference.named_parameters())
    grouped_params = dict(grouped.named_parameters())
    for name in (
        "router.gate.weight",
        "latent_down.weight",
        "latent_up.weight",
    ):
        assert reference_params[name].grad is not None
        assert grouped_params[name].grad is not None
        assert torch.allclose(
            reference_params[name].grad,
            grouped_params[name].grad,
            rtol=0.08,
            atol=0.02,
        ), name


def test_frozen_grouped_declines_trainable_experts(monkeypatch) -> None:
    layer = _layer()
    assert layer.experts[0] is not None
    layer.experts[0].requires_grad_(True)
    monkeypatch.setenv("MESH_FROZEN_EXPERT_GROUPED", "1")

    x = torch.randn(8, 16, dtype=torch.bfloat16)
    indices = torch.randint(0, 4, (8, 2))
    weights = torch.rand(8, 2, dtype=torch.bfloat16)

    assert layer._forward_frozen_exact_grouped(x, indices, weights) is None
