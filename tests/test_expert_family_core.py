from dataclasses import replace
import math

import pytest
import torch

from mesh.model.config import MeshModelConfig
from mesh.model.moe import MoELayer


def _family_core_layer(
    *,
    owned_experts: set[int] | None = None,
    expert_activation: str = "relu2",
) -> MoELayer:
    return MoELayer(
        d_model=4,
        n_routed_experts=4,
        num_experts_per_tok=3,
        moe_intermediate_size=6,
        n_shared_experts=0,
        latent_dim=4,
        expert_family_core_intermediate_size=3,
        expert_family_core_lanes=2,
        expert_family_core_gamma=0.25,
        owned_experts=owned_experts,
        expert_activation=expert_activation,
    )


def _reference_family_core_merge(
    layer: MoELayer,
    private: torch.Tensor,
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    core_out = torch.zeros_like(expert_input)
    for token in range(indices.shape[0]):
        for slot in range(indices.shape[1]):
            family_id = int(indices[token, slot]) // layer.expert_family_core_lanes
            core_out[token] = core_out[token] + weights[token, slot] * (
                layer.expert_family_cores[family_id](expert_input[token : token + 1])[0]
            )
    return (
        layer._expert_private_residual_scale * private
        + layer._expert_family_core_scale * core_out
    )


def test_family_core_uses_repo_owner_layout_and_aggregates_duplicate_mass() -> None:
    torch.manual_seed(7)
    layer = _family_core_layer()
    expert_input = torch.randn(2, 4)
    private = torch.randn(2, 4)
    # Experts 0 and 1 are the two owner lanes in family 0. Experts 2 and 3
    # are the two lanes in family 1.
    indices = torch.tensor([[0, 1, 3], [2, 3, 0]])
    weights = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]])

    actual = layer._merge_expert_family_cores(
        private,
        expert_input,
        indices,
        weights,
    )

    with torch.no_grad():
        expected_core = torch.zeros_like(expert_input)
        for token in range(indices.shape[0]):
            for slot in range(indices.shape[1]):
                expert_id = int(indices[token, slot])
                family_id = expert_id // layer.expert_family_core_lanes
                expected_core[token] += weights[token, slot] * (
                    layer.expert_family_cores[family_id](expert_input[token : token + 1])[0]
                )
        expected = math.sqrt(0.75) * private + math.sqrt(0.25) * expected_core

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    stats = layer._last_expert_family_core_stats
    assert float(stats["distinct_families_per_token"]) == 2.0
    assert float(stats["family_count"]) == 2.0
    assert float(stats["lanes"]) == 2.0


@pytest.mark.parametrize("expert_activation", ["relu2", "swiglu"])
def test_grouped_family_core_matches_independent_forward_and_backward(
    expert_activation: str,
) -> None:
    torch.manual_seed(19)
    grouped = _family_core_layer(expert_activation=expert_activation)
    reference = _family_core_layer(expert_activation=expert_activation)
    reference.load_state_dict(grouped.state_dict())

    grouped_input = torch.randn(5, 4, requires_grad=True)
    reference_input = grouped_input.detach().clone().requires_grad_(True)
    grouped_private = torch.randn(5, 4, requires_grad=True)
    reference_private = grouped_private.detach().clone().requires_grad_(True)
    indices = torch.tensor(
        [
            [0, 1, 3],
            [2, 3, 0],
            [1, 0, 1],
            [3, 2, 3],
            [0, 2, 1],
        ]
    )
    grouped_weights = torch.rand(5, 3, requires_grad=True)
    reference_weights = grouped_weights.detach().clone().requires_grad_(True)
    probe = torch.randn(5, 4)

    grouped_output = grouped._merge_expert_family_cores(
        grouped_private,
        grouped_input,
        indices,
        grouped_weights,
    )
    reference_output = _reference_family_core_merge(
        reference,
        reference_private,
        reference_input,
        indices,
        reference_weights,
    )
    grouped_output.backward(probe)
    reference_output.backward(probe)

    assert torch.allclose(grouped_output, reference_output, atol=2e-6, rtol=2e-6)
    assert torch.allclose(grouped_input.grad, reference_input.grad, atol=2e-6, rtol=2e-6)
    assert torch.allclose(
        grouped_private.grad,
        reference_private.grad,
        atol=2e-6,
        rtol=2e-6,
    )
    assert torch.allclose(
        grouped_weights.grad,
        reference_weights.grad,
        atol=2e-6,
        rtol=2e-6,
    )
    for grouped_parameter, reference_parameter in zip(
        grouped.expert_family_cores.parameters(),
        reference.expert_family_cores.parameters(),
        strict=True,
    ):
        assert grouped_parameter.grad is not None
        assert reference_parameter.grad is not None
        assert torch.allclose(
            grouped_parameter.grad,
            reference_parameter.grad,
            atol=2e-6,
            rtol=2e-6,
        )


def test_selected_family_core_path_matches_independent_forward_and_backward() -> None:
    torch.manual_seed(23)
    layer_kwargs = {
        "d_model": 4,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 6,
        "n_shared_experts": 0,
        "latent_dim": 4,
        "expert_family_core_intermediate_size": 3,
        "expert_family_core_lanes": 2,
        "expert_family_core_gamma": 0.25,
    }
    grouped = MoELayer(**layer_kwargs).to(dtype=torch.bfloat16)
    reference = MoELayer(**layer_kwargs).to(dtype=torch.bfloat16)
    reference.load_state_dict(grouped.state_dict())

    grouped_input = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    reference_input = grouped_input.detach().clone().requires_grad_(True)
    grouped_private = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    reference_private = grouped_private.detach().clone().requires_grad_(True)
    indices = torch.tensor([[0, 2], [4, 7], [1, 3], [6, 7], [0, 1]])
    grouped_weights = torch.rand(5, 2, dtype=torch.bfloat16, requires_grad=True)
    reference_weights = grouped_weights.detach().clone().requires_grad_(True)
    probe = torch.randn(5, 4, dtype=torch.bfloat16)

    grouped_output = grouped._merge_expert_family_cores(
        grouped_private,
        grouped_input,
        indices,
        grouped_weights,
    )
    reference_output = _reference_family_core_merge(
        reference,
        reference_private,
        reference_input,
        indices,
        reference_weights,
    )
    grouped_output.backward(probe)
    reference_output.backward(probe)

    assert torch.allclose(grouped_output, reference_output, atol=1e-2, rtol=1e-2)
    assert torch.allclose(grouped_input.grad, reference_input.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(grouped_weights.grad, reference_weights.grad, atol=1e-2, rtol=1e-2)
    for grouped_parameter, reference_parameter in zip(
        grouped.expert_family_cores.parameters(),
        reference.expert_family_cores.parameters(),
        strict=True,
    ):
        assert grouped_parameter.grad is not None
        assert reference_parameter.grad is not None
        assert torch.allclose(
            grouped_parameter.grad,
            reference_parameter.grad,
            atol=1e-2,
            rtol=1e-2,
        )


def test_family_core_preserves_exact_router_weight_gradient() -> None:
    torch.manual_seed(11)
    layer = _family_core_layer()
    expert_input = torch.randn(2, 4)
    private = torch.zeros_like(expert_input)
    indices = torch.tensor([[0, 2, 3], [1, 2, 3]])
    weights = torch.tensor(
        [[0.2, 0.3, 0.5], [0.4, 0.1, 0.5]],
        requires_grad=True,
    )
    probe = torch.randn_like(expert_input)

    output = layer._merge_expert_family_cores(
        private,
        expert_input,
        indices,
        weights,
    )
    output.backward(probe)

    with torch.no_grad():
        expected = torch.empty_like(weights)
        for token in range(indices.shape[0]):
            for slot in range(indices.shape[1]):
                family_id = int(indices[token, slot]) // 2
                core_output = layer.expert_family_cores[family_id](
                    expert_input[token : token + 1]
                )[0]
                expected[token, slot] = math.sqrt(0.25) * torch.dot(
                    core_output,
                    probe[token],
                )
    assert torch.allclose(weights.grad, expected, atol=1e-6, rtol=1e-6)


def test_family_core_restores_input_vjp_when_private_residual_is_detached() -> None:
    layer = _family_core_layer()
    with torch.no_grad():
        for core in layer.expert_family_cores:
            core.up_proj.weight.fill_(0.5)
            core.down_proj.weight.fill_(0.25)

    expert_input = torch.ones(2, 4, requires_grad=True)
    detached_private = torch.zeros_like(expert_input).detach()
    indices = torch.tensor([[0, 2, 3], [1, 2, 3]])
    weights = torch.full((2, 3), 1.0 / 3.0)

    output = layer._merge_expert_family_cores(
        detached_private,
        expert_input,
        indices,
        weights,
    )
    output.sum().backward()

    assert expert_input.grad is not None
    assert torch.count_nonzero(expert_input.grad) == expert_input.numel()
    assert all(core.up_proj.weight.grad is not None for core in layer.expert_family_cores)


def test_family_core_is_live_in_allreal_forward() -> None:
    layer = _family_core_layer()
    x = torch.randn(2, 3, 4, requires_grad=True)

    output = layer(x)
    output.square().mean().backward()

    assert output.shape == x.shape
    assert all(core.up_proj.weight.grad is not None for core in layer.expert_family_cores)
    assert layer._last_expert_family_core_stats


def test_family_core_is_live_in_surrogate_forward() -> None:
    layer = _family_core_layer(owned_experts={0, 2}).to(dtype=torch.bfloat16)
    # 2e67ffb (2026-09-13): install_surrogates sizes the surrogate buffers in
    # torch.get_default_dtype() (the trainer's bf16 construction window), no
    # longer in the pre-norm gain's dtype (fp32 under MESH_NORM_GAIN_FP32), so
    # a bf16 layer installs its surrogates under a bf16 default-dtype window.
    previous_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer.install_surrogates(
            owned_experts={0, 2},
            owned_shared=set(),
            surrogate_rank=2,
            shared_surrogate_rank=2,
            detach_routed=True,
        )
    finally:
        torch.set_default_dtype(previous_default)
    x = torch.randn(2, 3, 4, dtype=torch.bfloat16, requires_grad=True)

    output = layer(x)
    output.square().mean().backward()

    assert output.shape == x.shape
    assert all(core.up_proj.weight.grad is not None for core in layer.expert_family_cores)
    assert layer._last_expert_family_core_stats


def test_surrogate_refit_target_excludes_family_core() -> None:
    layer = _family_core_layer(owned_experts={0})
    layer.install_surrogates(
        owned_experts={0},
        owned_shared=set(),
        surrogate_rank=2,
        shared_surrogate_rank=2,
        detach_routed=True,
    )
    layer._cal_ring_x.append(torch.randn(8, 4))
    layer._cal_ring_indices.append(torch.zeros(8, 3, dtype=torch.int16))

    core_calls = 0

    def count_core_calls(_module, _inputs, _output) -> None:
        nonlocal core_calls
        core_calls += 1

    handles = [core.register_forward_hook(count_core_calls) for core in layer.expert_family_cores]
    try:
        assert layer.refit_owned_surrogates(n_steps=0) == {0}
    finally:
        for handle in handles:
            handle.remove()

    assert core_calls == 0


def test_family_core_initialization_is_independent_of_resident_expert_subset() -> None:
    torch.manual_seed(123)
    full = _family_core_layer()
    torch.manual_seed(123)
    sparse = _family_core_layer(owned_experts={0, 2})

    assert len(full.expert_family_cores) == len(sparse.expert_family_cores)
    for full_core, sparse_core in zip(
        full.expert_family_cores,
        sparse.expert_family_cores,
        strict=True,
    ):
        for full_parameter, sparse_parameter in zip(
            full_core.parameters(),
            sparse_core.parameters(),
            strict=True,
        ):
            assert torch.equal(full_parameter, sparse_parameter)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"expert_family_core_lanes": 2}, "positive family core intermediate"),
        (
            {
                "expert_family_core_intermediate_size": 3,
                "expert_family_core_lanes": 3,
                "expert_family_core_gamma": 0.1,
            },
            "must divide",
        ),
        (
            {
                "expert_family_core_intermediate_size": 3,
                "expert_family_core_lanes": 2,
                "expert_family_core_gamma": 1.0,
            },
            "must be in",
        ),
    ],
)
def test_family_core_rejects_invalid_geometry(kwargs: dict[str, object], message: str) -> None:
    base = {
        "d_model": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 6,
        "n_shared_experts": 0,
    }
    with pytest.raises(ValueError, match=message):
        MoELayer(**base, **kwargs)


def test_family_core_parameter_count_tracks_total_and_active_families() -> None:
    cfg = replace(
        MeshModelConfig.tiny(),
        n_routed_experts=4,
        num_experts_per_tok=1,
        moe_latent_dim=4,
        expert_family_core_intermediate_size=3,
        expert_family_core_lanes=2,
        expert_family_core_gamma=0.25,
    )
    counts = cfg.count_params()
    per_core = 2 * 4 * 3
    expected_total = 2 * per_core * cfg.n_moe_layers

    assert counts["moe_family_core"] == expected_total

    no_core = replace(
        cfg,
        expert_family_core_intermediate_size=0,
        expert_family_core_lanes=0,
        expert_family_core_gamma=0.0,
    ).count_params()
    assert counts["total"] - no_core["total"] == expected_total
    assert counts["active"] - no_core["active"] == per_core * cfg.n_moe_layers
