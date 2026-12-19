from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from mesh.model.attention import AttentionLayer
from mesh.optim.muon import (
    HybridMuonAdamW,
    _dequantize_blockwise_int8,
    _quantize_blockwise_int8,
    build_muon_parameter_plan,
    newton_schulz_orthogonalize,
    normuon_normalize,
)


class _Expert(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(width, 2 * width, bias=False)
        self.down_proj = nn.Linear(2 * width, width, bias=False)


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attention": AttentionLayer(
                            d_model=8,
                            n_q_heads=4,
                            n_kv_heads=2,
                            head_dim=2,
                        ),
                        "experts": nn.ModuleList([_Expert(8), _Expert(8)]),
                        "router": nn.Linear(8, 2, bias=False),
                        "index_q_down": nn.Linear(8, 4, bias=False),
                    }
                )
            ]
        )
        self.hidden = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 32, bias=False)


def _groups(model: nn.Module, *, lr: float = 1e-2) -> list[dict]:
    return [{"params": list(model.parameters()), "lr": lr, "weight_decay": 0.0}]


def _reference_ns(matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    x = matrix.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (1.01 * x.norm().clamp_min(1e-7))
    for _ in range(steps):
        a = x @ x.transpose(-2, -1)
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.transpose(-2, -1) if transposed else x


def _reference_normuon(
    update: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    original_norm = update.float().norm(dim=(-2, -1), keepdim=True)
    next_moment = beta2 * second_moment + (1.0 - beta2) * update.float().square().mean(
        dim=-1, keepdim=True
    )
    normalized = update.float() / (next_moment.sqrt() + eps)
    normalized.mul_(
        original_norm
        / normalized.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    )
    return normalized.to(update.dtype), next_moment


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (5, 5)])
def test_newton_schulz_matches_canonical_reference(shape: tuple[int, int]) -> None:
    torch.manual_seed(11)
    matrix = torch.randn(shape)
    actual = newton_schulz_orthogonalize(matrix)
    expected = _reference_ns(matrix)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_normuon_normalization_matches_reference_and_preserves_norm() -> None:
    torch.manual_seed(5)
    updates = torch.randn(3, 5, 7)
    second_moment = torch.rand(3, 5, 1)
    expected, expected_moment = _reference_normuon(updates, second_moment.clone())

    actual_moment = second_moment.clone()
    actual = normuon_normalize(updates, actual_moment)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_moment, expected_moment, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        actual.float().norm(dim=(-2, -1)),
        updates.float().norm(dim=(-2, -1)),
        rtol=1e-6,
        atol=1e-6,
    )


def test_headwise_normuon_matches_independent_neuron_normalization() -> None:
    torch.manual_seed(6)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model),
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_variant="normuon",
        muon_beta2=0.95,
        muon_momentum=0.0,
        muon_nesterov=False,
        muon_momentum_dtype="fp32",
        muon_max_batch_elements=64,
    )
    parameter = model.layers[0]["attention"].q_proj.weight
    before = parameter.detach().clone()
    gradient = torch.randn_like(parameter)
    parameter.grad = gradient.clone()
    optimizer.step()

    expected = before.clone()
    expected_second = torch.zeros(parameter.shape[0], 1)
    for head in range(4):
        rows = slice(2 * head, 2 * (head + 1))
        orthogonal = _reference_ns(gradient[rows])
        update, second = _reference_normuon(
            orthogonal,
            torch.zeros(2, 1),
        )
        expected_second[rows] = second
        scale = 0.2 * math.sqrt(max(update.shape))
        expected[rows].add_(update, alpha=-1e-2 * scale)

    torch.testing.assert_close(parameter, expected, rtol=1e-6, atol=1e-6)
    state = optimizer.muon.state[parameter]
    torch.testing.assert_close(
        state["normuon_second_moment"], expected_second, rtol=1e-6, atol=1e-6
    )
    assert optimizer.metrics()["optimizer_normuon_enabled"] == 1


def test_plan_splits_attention_heads_and_keeps_experts_independent() -> None:
    model = _ToyModel()
    targeted = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    specs = {spec.name: spec for spec in targeted.specs}

    q = specs["layers.0.attention.q_proj.weight"]
    k = specs["layers.0.attention.k_proj.weight"]
    v = specs["layers.0.attention.v_proj.weight"]
    assert [unit.rows for unit in q.units] == [2, 2, 2, 2]
    assert [unit.rows for unit in k.units] == [2, 2]
    assert [unit.rows for unit in v.units] == [2, 2]
    assert len(specs["layers.0.attention.o_proj.weight"].units) == 1
    assert len(specs["layers.0.experts.0.up_proj.weight"].units) == 1
    assert len(specs["layers.0.experts.1.up_proj.weight"].units) == 1
    assert "layers.0.router.weight" not in specs
    assert "layers.0.index_q_down.weight" not in specs
    assert "embed.weight" not in specs
    assert "lm_head.weight" not in specs
    assert "hidden.weight" not in specs

    hidden = build_muon_parameter_plan(model, scope="hidden", head_group_size=2)
    hidden_specs = {spec.name: spec for spec in hidden.specs}
    assert len(hidden_specs["layers.0.attention.q_proj.weight"].units) == 2
    assert "hidden.weight" in hidden_specs


def test_headwise_step_uses_independent_scaled_muon_updates() -> None:
    torch.manual_seed(7)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model),
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_momentum=0.0,
        muon_nesterov=False,
        muon_momentum_dtype="fp32",
        muon_max_batch_elements=64,
    )
    parameter = model.layers[0]["attention"].q_proj.weight
    before = parameter.detach().clone()
    gradient = torch.randn_like(parameter)
    parameter.grad = gradient.clone()
    optimizer.step()

    expected = before.clone()
    for head in range(4):
        rows = slice(2 * head, 2 * (head + 1))
        update = _reference_ns(gradient[rows])
        scale = 0.2 * math.sqrt(max(update.shape))
        expected[rows].add_(update, alpha=-1e-2 * scale)
    torch.testing.assert_close(parameter, expected, rtol=1e-6, atol=1e-6)
    assert optimizer.metrics()["optimizer_muon_active_units"] == 4


def test_muon_step_advances_parameter_version_for_derived_weight_caches() -> None:
    torch.manual_seed(17)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model),
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_momentum=0.0,
        muon_nesterov=False,
        muon_momentum_dtype="fp32",
    )
    parameter = model.layers[0]["experts"][0].up_proj.weight
    initial_version = parameter._version
    parameter.grad = torch.randn_like(parameter)

    optimizer.step()

    assert parameter._version > initial_version


def test_muon_lr_multiplier_controls_update_and_decoupled_weight_decay() -> None:
    torch.manual_seed(13)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    groups = _groups(model, lr=1e-2)
    groups[0]["weight_decay"] = 0.25
    optimizer = HybridMuonAdamW(
        groups,
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_lr_multiplier=2.0,
        muon_momentum=0.0,
        muon_nesterov=False,
        muon_momentum_dtype="fp32",
    )
    parameter = model.layers[0]["attention"].q_proj.weight
    before = parameter.detach().clone()
    gradient = torch.randn_like(parameter)
    parameter.grad = gradient.clone()
    optimizer.step()

    expected = before.mul(1.0 - 2e-2 * 0.25)
    for head in range(4):
        rows = slice(2 * head, 2 * (head + 1))
        update = _reference_ns(gradient[rows])
        scale = 0.2 * math.sqrt(max(update.shape))
        expected[rows].add_(update, alpha=-2e-2 * scale)
    torch.testing.assert_close(parameter, expected, rtol=1e-6, atol=1e-6)


def test_routed_expert_lr_multiplier_does_not_change_attention_muon() -> None:
    torch.manual_seed(15)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model, lr=1e-2),
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_routed_expert_lr_multiplier=0.5,
        muon_momentum=0.0,
        muon_nesterov=False,
        muon_momentum_dtype="fp32",
    )
    attention = model.layers[0]["attention"].q_proj.weight
    expert = model.layers[0]["experts"][0].up_proj.weight
    attention_before = attention.detach().clone()
    expert_before = expert.detach().clone()
    attention_grad = torch.randn_like(attention)
    expert_grad = torch.randn_like(expert)
    attention.grad = attention_grad.clone()
    expert.grad = expert_grad.clone()
    optimizer.step()

    expected_attention = attention_before.clone()
    for head in range(4):
        rows = slice(2 * head, 2 * (head + 1))
        update = _reference_ns(attention_grad[rows])
        scale = 0.2 * math.sqrt(max(update.shape))
        expected_attention[rows].add_(update, alpha=-1e-2 * scale)
    expert_update = _reference_ns(expert_grad)
    expert_scale = 0.2 * math.sqrt(max(expert_update.shape))
    expected_expert = expert_before.add(expert_update, alpha=-0.5e-2 * expert_scale)

    torch.testing.assert_close(attention, expected_attention, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(expert, expected_expert, rtol=1e-6, atol=1e-6)
    assert optimizer.metrics()["optimizer_muon_routed_expert_lr_multiplier"] == 0.5


def test_routed_expert_output_can_be_kept_on_adamw() -> None:
    model = _ToyModel()
    plan = build_muon_parameter_plan(
        model,
        scope="hidden",
        head_group_size=1,
        routed_expert_output_adamw=True,
    )
    muon_names = {spec.name for spec in plan.specs}
    excluded = dict(plan.excluded)

    assert "layers.0.experts.0.up_proj.weight" in muon_names
    assert "layers.0.experts.0.down_proj.weight" not in muon_names
    assert (
        excluded["layers.0.experts.0.down_proj.weight"]
        == "routed_expert_output_adamw"
    )
    assert "layers.0.attention.q_proj.weight" in muon_names


def test_muon_category_telemetry_reports_applied_update_and_int8_error() -> None:
    torch.manual_seed(17)
    model = _ToyModel()
    plan = build_muon_parameter_plan(model, scope="targeted", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model),
        plan=plan,
        lr=1e-2,
        adamw_backend="torch",
        muon_momentum_dtype="int8",
        muon_state_block_size=16,
        muon_telemetry_every=1,
    )
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    metrics = optimizer.metrics()

    assert metrics["optimizer_muon_telemetry_collected"] == 1
    for category in ("attention", "attention_head", "routed_expert"):
        prefix = f"optimizer_muon_{category}"
        assert metrics[f"{prefix}_elements"] > 0
        assert metrics[f"{prefix}_weight_rms"] > 0.0
        assert metrics[f"{prefix}_gradient_rms"] > 0.0
        assert metrics[f"{prefix}_step_rms"] > 0.0
        assert metrics[f"{prefix}_relative_step_rms"] > 0.0
        assert metrics[f"{prefix}_momentum_quant_relative_rms"] >= 0.0


def test_int8_momentum_quantization_is_block_local_and_bounded() -> None:
    torch.manual_seed(19)
    values = torch.randn(3, 1031) * torch.tensor([[0.1], [1.0], [10.0]])
    quantized, scales = _quantize_blockwise_int8(values, block_size=128)
    restored = _dequantize_blockwise_int8(
        quantized,
        scales,
        block_size=128,
        dtype=torch.float32,
    )
    assert quantized.dtype == torch.int8
    assert scales.shape == (3, 9)
    error = (restored - values).abs().view(3, -1)
    per_value_bound = scales.repeat_interleave(128, dim=1)[:, : values.shape[1]] / 2
    assert torch.all(error <= per_value_bound + 1e-6)


def test_adamw_exclusions_match_plain_adamw() -> None:
    torch.manual_seed(23)
    model = _ToyModel()
    reference_embedding = nn.Parameter(model.embed.weight.detach().clone())
    plan = build_muon_parameter_plan(model, scope="targeted")
    optimizer = HybridMuonAdamW(
        _groups(model, lr=3e-3),
        plan=plan,
        lr=3e-3,
        adamw_backend="torch",
        muon_momentum_dtype="fp32",
    )
    reference = torch.optim.AdamW([reference_embedding], lr=3e-3, weight_decay=0.0)
    gradient = torch.randn_like(reference_embedding)
    model.embed.weight.grad = gradient.clone()
    reference_embedding.grad = gradient.clone()
    optimizer.step()
    reference.step()
    torch.testing.assert_close(model.embed.weight, reference_embedding, rtol=0, atol=0)


@pytest.mark.parametrize("muon_variant", ["scaled_muon", "normuon"])
def test_hybrid_checkpoint_roundtrip_preserves_int8_state_and_next_step(
    muon_variant: str,
) -> None:
    torch.manual_seed(29)
    model_a = _ToyModel()
    model_b = copy.deepcopy(model_a)
    plan_a = build_muon_parameter_plan(model_a, scope="targeted")
    plan_b = build_muon_parameter_plan(model_b, scope="targeted")
    optimizer_a = HybridMuonAdamW(
        _groups(model_a),
        plan=plan_a,
        lr=1e-2,
        adamw_backend="torch",
        muon_variant=muon_variant,
        muon_momentum_dtype="int8",
        muon_state_block_size=16,
    )
    optimizer_b = HybridMuonAdamW(
        _groups(model_b),
        plan=plan_b,
        lr=1e-2,
        adamw_backend="torch",
        muon_variant=muon_variant,
        muon_momentum_dtype="int8",
        muon_state_block_size=16,
    )

    for parameter_a, parameter_b in zip(model_a.parameters(), model_b.parameters()):
        gradient = torch.randn_like(parameter_a)
        parameter_a.grad = gradient.clone()
        parameter_b.grad = gradient.clone()
    optimizer_a.step()
    # torch.save/load breaks tensor aliasing; deepcopy models that real roundtrip.
    optimizer_b.load_state_dict(copy.deepcopy(optimizer_a.state_dict()))
    model_b.load_state_dict(model_a.state_dict())

    optimizer_a.zero_grad()
    optimizer_b.zero_grad()
    for parameter_a, parameter_b in zip(model_a.parameters(), model_b.parameters()):
        gradient = torch.randn_like(parameter_a)
        parameter_a.grad = gradient.clone()
        parameter_b.grad = gradient.clone()
    optimizer_a.step()
    optimizer_b.step()
    for parameter_a, parameter_b in zip(model_a.parameters(), model_b.parameters()):
        torch.testing.assert_close(parameter_a, parameter_b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only optimizer smoke")
def test_cuda_int8_muon_with_bnb_adamw_exclusions() -> None:
    torch.manual_seed(31)
    model = _ToyModel().cuda().to(dtype=torch.bfloat16)
    plan = build_muon_parameter_plan(model, scope="hidden", head_group_size=1)
    optimizer = HybridMuonAdamW(
        _groups(model),
        plan=plan,
        lr=1e-2,
        adamw_backend="bnb8bit",
        muon_momentum_dtype="int8",
        muon_state_block_size=16,
        muon_max_batch_elements=64,
    )
    for _ in range(2):
        optimizer.zero_grad()
        for parameter in model.parameters():
            parameter.grad = torch.randn_like(parameter)
        optimizer.step()
    torch.cuda.synchronize()
    assert optimizer.adamw_backend == "bnb8bit"
    assert optimizer.metrics()["optimizer_muon_active_units"] > 0
    assert optimizer.metrics()["optimizer_muon_state_bytes"] > 0
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())

    resumed_model = copy.deepcopy(model)
    resumed_plan = build_muon_parameter_plan(
        resumed_model,
        scope="hidden",
        head_group_size=1,
    )
    resumed_optimizer = HybridMuonAdamW(
        _groups(resumed_model),
        plan=resumed_plan,
        lr=1e-2,
        adamw_backend="bnb8bit",
        muon_momentum_dtype="int8",
        muon_state_block_size=16,
        muon_max_batch_elements=64,
    )
    resumed_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    optimizer.zero_grad()
    resumed_optimizer.zero_grad()
    for parameter, resumed_parameter in zip(model.parameters(), resumed_model.parameters()):
        gradient = torch.randn_like(parameter)
        parameter.grad = gradient.clone()
        resumed_parameter.grad = gradient.clone()
    optimizer.step()
    resumed_optimizer.step()
    torch.cuda.synchronize()
    for parameter, resumed_parameter in zip(model.parameters(), resumed_model.parameters()):
        torch.testing.assert_close(parameter, resumed_parameter, rtol=0, atol=0)
