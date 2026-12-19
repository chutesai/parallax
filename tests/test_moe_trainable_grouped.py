import torch

from mesh.model.moe import MoELayer


def _layer() -> MoELayer:
    torch.manual_seed(31)
    return MoELayer(
        d_model=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        n_shared_experts=0,
        latent_dim=16,
        expert_ternary=True,
    ).to(dtype=torch.bfloat16)


def test_trainable_grouped_matches_reference_forward_and_backward(monkeypatch) -> None:
    reference = _layer()
    grouped = _layer()
    torch.manual_seed(37)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    monkeypatch.setenv("MESH_TRAINABLE_EXPERT_GROUPED", "0")
    x_reference = x.clone().requires_grad_(True)
    output_reference = reference(x_reference)
    output_reference.float().square().mean().backward()

    monkeypatch.setenv("MESH_TRAINABLE_EXPERT_GROUPED", "1")
    x_grouped = x.clone().requires_grad_(True)
    output_grouped = grouped(x_grouped)
    output_grouped.float().square().mean().backward()

    assert torch.allclose(output_reference, output_grouped, rtol=0.03, atol=0.02)
    assert torch.allclose(x_reference.grad, x_grouped.grad, rtol=0.06, atol=0.02)

    reference_params = dict(reference.named_parameters())
    grouped_params = dict(grouped.named_parameters())
    names = (
        "router.gate.weight",
        "latent_down.weight",
        "latent_up.weight",
        "experts.0.up_proj.weight",
        "experts.0.down_proj.weight",
    )
    for name in names:
        assert reference_params[name].grad is not None
        assert grouped_params[name].grad is not None
        assert torch.allclose(
            reference_params[name].grad,
            grouped_params[name].grad,
            rtol=0.12,
            atol=0.025,
        ), name


def test_trainable_grouped_matches_swiglu_forward_and_backward(monkeypatch) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def make_layer() -> MoELayer:
        torch.manual_seed(47)
        return MoELayer(
            d_model=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            n_shared_experts=0,
            latent_dim=32,
            expert_ternary=True,
            expert_activation="swiglu",
        ).to(device=device, dtype=torch.bfloat16)

    torch.manual_seed(53)
    x = torch.randn(2, 8, 32, device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("MESH_TRAINABLE_EXPERT_GROUPED", "0")
    reference = make_layer()
    x_reference = x.clone().requires_grad_(True)
    output_reference = reference(x_reference)
    output_reference.float().square().mean().backward()

    monkeypatch.setenv("MESH_TRAINABLE_EXPERT_GROUPED", "1")
    grouped = make_layer()
    x_grouped = x.clone().requires_grad_(True)
    output_grouped = grouped(x_grouped)
    output_grouped.float().square().mean().backward()

    assert torch.allclose(output_reference, output_grouped, rtol=0.03, atol=0.02)
    assert torch.allclose(x_reference.grad, x_grouped.grad, rtol=0.08, atol=0.025)

    reference_params = dict(reference.named_parameters())
    grouped_params = dict(grouped.named_parameters())
    names = (
        "router.gate.weight",
        "latent_down.weight",
        "latent_up.weight",
        "experts.0.gate_proj.weight",
        "experts.0.up_proj.weight",
        "experts.0.down_proj.weight",
    )
    for name in names:
        assert reference_params[name].grad is not None
        assert grouped_params[name].grad is not None
        assert torch.allclose(
            reference_params[name].grad,
            grouped_params[name].grad,
            rtol=0.15,
            atol=0.03,
        ), name


def test_trainable_grouped_preserves_high_topk_gradient_scale(monkeypatch) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def make_layer() -> MoELayer:
        torch.manual_seed(41)
        return MoELayer(
            d_model=32,
            n_routed_experts=32,
            num_experts_per_tok=24,
            moe_intermediate_size=24,
            n_shared_experts=0,
            latent_dim=16,
            expert_ternary=True,
        ).to(device=device, dtype=torch.bfloat16)

    def run(layer: MoELayer, x: torch.Tensor, grouped: bool):
        monkeypatch.setenv("MESH_TRAINABLE_EXPERT_GROUPED", "1" if grouped else "0")
        value = x.clone().requires_grad_(True)
        output = layer(value)
        output.float().square().mean().backward()
        grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in layer.named_parameters()
            if parameter.grad is not None
        }
        return output.detach(), value.grad.detach(), grads

    torch.manual_seed(43)
    x = torch.randn(2, 16, 32, device=device, dtype=torch.bfloat16)
    ref_output, ref_input_grad, ref_grads = run(make_layer(), x, grouped=False)
    grouped_output, grouped_input_grad, grouped_grads = run(make_layer(), x, grouped=True)

    assert torch.allclose(ref_output, grouped_output, rtol=0.03, atol=0.02)
    assert torch.allclose(ref_input_grad, grouped_input_grad, rtol=0.05, atol=0.02)
    assert grouped_grads.keys() == ref_grads.keys()
    for name in ref_grads:
        assert torch.allclose(ref_grads[name], grouped_grads[name], rtol=0.08, atol=0.025), name
