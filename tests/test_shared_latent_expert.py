from dataclasses import replace

import pytest
import torch

from mesh.model.config import MeshModelConfig
from mesh.model.moe import MoELayer


def test_shared_expert_reuses_routed_latent_coordinate() -> None:
    layer = MoELayer(
        d_model=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        n_shared_experts=1,
        shared_expert_intermediate_size=3,
        latent_dim=4,
        shared_expert_use_routed_latent=True,
    )

    assert layer.shared_experts[0].up_proj.in_features == 4
    assert not hasattr(layer, "shared_latent_down")
    assert not hasattr(layer, "shared_latent_up")

    x = torch.randn(2, 3, 8, requires_grad=True)
    output = layer(x)
    output.square().mean().backward()
    assert output.shape == x.shape
    assert layer.latent_down.weight.grad is not None
    assert layer.latent_up.weight.grad is not None
    assert layer.shared_experts[0].up_proj.weight.grad is not None
    assert layer._last_shared_expert_stats["shared_to_routed_rms"].isfinite()


def test_shared_routed_latent_rejects_conflicting_coordinate() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        MoELayer(
            d_model=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=6,
            n_shared_experts=1,
            latent_dim=4,
            shared_latent_dim=3,
            shared_expert_use_routed_latent=True,
        )


def test_shared_routed_latent_parameter_count_has_no_extra_projection() -> None:
    cfg = replace(
        MeshModelConfig.tiny(),
        n_shared_experts=1,
        shared_expert_intermediate_size=3,
        moe_latent_dim=4,
        shared_latent_dim=None,
        shared_expert_use_routed_latent=True,
    )
    counts = cfg.count_params()
    expected_per_layer = 2 * 4 * 3
    assert counts["moe_shared"] == expected_per_layer * cfg.n_moe_layers


def test_zero_initialized_shared_expert_is_a_neutral_rng_preserving_branch() -> None:
    kwargs = dict(
        d_model=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        latent_dim=4,
        shared_expert_use_routed_latent=True,
    )
    torch.manual_seed(123)
    baseline = MoELayer(**kwargs, n_shared_experts=0)
    baseline_rng = torch.random.get_rng_state()

    torch.manual_seed(123)
    shared = MoELayer(
        **kwargs,
        n_shared_experts=1,
        shared_expert_intermediate_size=3,
        shared_expert_output_scale=0.25,
        shared_expert_zero_init_output=True,
    )
    shared_rng = torch.random.get_rng_state()

    assert torch.equal(baseline_rng, shared_rng)
    assert torch.count_nonzero(shared.shared_experts[0].down_proj.weight) == 0
    for name, value in baseline.state_dict().items():
        assert torch.equal(value, shared.state_dict()[name]), name

    x = torch.randn(2, 3, 8)
    assert torch.equal(baseline(x), shared(x))


def test_shared_expert_output_scale_is_applied_before_latent_up() -> None:
    layer = MoELayer(
        d_model=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        n_shared_experts=1,
        shared_expert_intermediate_size=3,
        latent_dim=4,
        shared_expert_use_routed_latent=True,
        shared_expert_output_scale=0.25,
    )
    routed = torch.full((3, 4), 2.0)
    shared = torch.full((3, 4), 4.0)

    merged = layer._merge_routed_latent_shared(routed, shared)

    assert torch.equal(merged, torch.full((3, 4), 3.0))
    stats = layer._last_shared_expert_stats
    assert stats["output_scale"].item() == pytest.approx(0.25)
    assert stats["shared_raw_rms"].item() == pytest.approx(4.0)
    assert stats["shared_rms"].item() == pytest.approx(1.0)
    assert stats["shared_to_routed_rms"].item() == pytest.approx(0.5)


def test_shared_expert_output_scale_must_be_nonnegative() -> None:
    with pytest.raises(ValueError, match="must be nonnegative"):
        MoELayer(
            d_model=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=6,
            n_shared_experts=1,
            shared_expert_output_scale=-0.1,
        )
