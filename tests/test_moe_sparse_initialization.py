import torch

from mesh.model.moe import MoELayer


def _build_layer(*, seed: int, owned_experts: set[int] | None) -> MoELayer:
    torch.manual_seed(seed)
    return MoELayer(
        d_model=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=48,
        n_shared_experts=0,
        latent_dim=16,
        expert_ternary=True,
        owned_experts=owned_experts,
        moe_idx=3,
    )


def test_sparse_and_full_builds_share_initialization() -> None:
    full = _build_layer(seed=42, owned_experts=None)
    sparse = _build_layer(seed=42, owned_experts={0, 3, 7})

    full_params = dict(full.named_parameters())
    sparse_params = dict(sparse.named_parameters())
    for name in (
        "norm.weight",
        "router.gate.weight",
        "latent_down.weight",
        "latent_up.weight",
    ):
        assert torch.equal(full_params[name], sparse_params[name]), name

    for expert_id in (0, 3, 7):
        full_expert = full.experts[expert_id]
        sparse_expert = sparse.experts[expert_id]
        assert full_expert is not None
        assert sparse_expert is not None
        for full_param, sparse_param in zip(
            full_expert.parameters(), sparse_expert.parameters(), strict=True
        ):
            assert torch.equal(full_param, sparse_param)


def test_expert_initialization_respects_model_seed() -> None:
    first = _build_layer(seed=42, owned_experts={3})
    second = _build_layer(seed=43, owned_experts={3})

    assert first.experts[3] is not None
    assert second.experts[3] is not None
    assert not torch.equal(
        first.experts[3].up_proj.weight,
        second.experts[3].up_proj.weight,
    )
