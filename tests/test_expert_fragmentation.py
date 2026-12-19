from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from mesh.model.expert import ExpertMLP, SwiGLUExpertMLP
from mesh.model.moe import MoELayer
from mesh.model.expert_fragmentation import (
    assemble_fragment_gradients,
    build_fragment_partition,
    concatenate_parameter_gradients,
    evaluate_fragment,
    fragment_importance,
    install_fragment_gradient_control,
    install_fragment_surrogate_runtime,
    refit_and_exchange_fragment_surrogates,
    validate_fragment_partition,
)
from mesh.model.moe_grouped import grouped_bmm_moe_fragment_forward


@pytest.mark.parametrize("strategy", ["contiguous", "interleaved", "random"])
def test_fragment_partition_exactly_covers_hidden_width(strategy: str) -> None:
    partition = build_fragment_partition(24, 4, strategy=strategy, seed=13)

    assert [int(value.numel()) for value in partition] == [6, 6, 6, 6]
    assert torch.equal(torch.cat(partition).sort().values, torch.arange(24))
    if strategy == "random":
        assert all(
            torch.equal(left, right)
            for left, right in zip(
                partition,
                build_fragment_partition(24, 4, strategy="random", seed=13),
                strict=True,
            )
        )


def test_importance_partition_balances_heavy_channels() -> None:
    importance = torch.tensor([100.0, 80.0, 60.0, 40.0, 8.0, 7.0, 6.0, 5.0])
    partition = build_fragment_partition(
        8,
        2,
        strategy="importance",
        importance=importance,
    )
    totals = [float(importance.index_select(0, value).sum()) for value in partition]

    assert max(totals) - min(totals) <= 8.0


def test_partition_validation_rejects_duplicate_channel() -> None:
    with pytest.raises(ValueError, match="each channel exactly once"):
        validate_fragment_partition(
            (torch.tensor([0, 1]), torch.tensor([1, 3])),
            hidden_width=4,
        )


@pytest.mark.parametrize("swiglu", [False, True])
def test_fragment_sum_matches_full_expert_and_autograd(swiglu: bool) -> None:
    generator = torch.Generator().manual_seed(7)
    rows, input_width, hidden_width, output_width = 5, 6, 12, 6
    x = torch.randn(rows, input_width, generator=generator)
    up = torch.randn(hidden_width, input_width, generator=generator)
    down = torch.randn(output_width, hidden_width, generator=generator)
    gate = (
        torch.randn(hidden_width, input_width, generator=generator)
        if swiglu
        else None
    )
    covector = torch.randn(rows, output_width, generator=generator)
    scale = torch.linspace(0.5, 1.5, rows)
    partition = build_fragment_partition(hidden_width, 3, strategy="interleaved")

    evaluations = [
        evaluate_fragment(
            x,
            covector,
            up,
            down,
            channels,
            gate_weight=gate,
            sample_scale=scale,
        )
        for channels in partition
    ]
    fragment_output = sum(value.output for value in evaluations)
    fragment_input_vjp = sum(value.input_vjp for value in evaluations)
    fragment_up, fragment_down, fragment_gate = assemble_fragment_gradients(
        partition,
        evaluations,
        hidden_width=hidden_width,
    )

    x_ref = x.clone().requires_grad_(True)
    up_ref = up.clone().requires_grad_(True)
    down_ref = down.clone().requires_grad_(True)
    gate_ref = gate.clone().requires_grad_(True) if gate is not None else None
    up_pre = x_ref @ up_ref.t()
    hidden = (
        torch.nn.functional.silu(x_ref @ gate_ref.t()) * up_pre
        if gate_ref is not None
        else torch.relu(up_pre).square()
    )
    output = hidden @ down_ref.t()
    (output * covector * scale.unsqueeze(1)).sum().backward()

    torch.testing.assert_close(fragment_output, output.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fragment_input_vjp, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fragment_up, up_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fragment_down, down_ref.grad, rtol=1e-5, atol=1e-5)
    if swiglu:
        assert fragment_gate is not None and gate_ref is not None
        torch.testing.assert_close(fragment_gate, gate_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert fragment_gate is None


def test_assemble_uses_each_fragment_owners_local_gradient() -> None:
    generator = torch.Generator().manual_seed(19)
    up = torch.randn(8, 4, generator=generator)
    down = torch.randn(4, 8, generator=generator)
    partition = build_fragment_partition(8, 2, strategy="interleaved")
    evaluations = []
    for owner, channels in enumerate(partition):
        x = torch.randn(3, 4, generator=generator) + owner
        covector = torch.randn(3, 4, generator=generator)
        evaluations.append(evaluate_fragment(x, covector, up, down, channels))

    assembled_up, assembled_down, assembled_gate = assemble_fragment_gradients(
        partition,
        evaluations,
        hidden_width=8,
    )

    assert assembled_gate is None
    for channels, evaluation in zip(partition, evaluations, strict=True):
        torch.testing.assert_close(
            assembled_up.index_select(0, channels), evaluation.up_gradient
        )
        torch.testing.assert_close(
            assembled_down.index_select(1, channels), evaluation.down_gradient
        )
    assert concatenate_parameter_gradients(assembled_up, assembled_down).numel() == 64


def test_fragment_importance_combines_forward_and_utility_energy() -> None:
    hidden = torch.tensor([[1.0, 0.0], [2.0, 1.0]])
    down = torch.tensor([[1.0, 0.5], [0.0, 0.5]])
    covector = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    importance = fragment_importance(hidden, down, covector)

    assert importance.shape == (2,)
    assert bool((importance >= 0).all())
    assert float(importance[0]) > float(importance[1])


class _ToyMoE(torch.nn.Module):
    def __init__(self, expert_type: type[torch.nn.Module]) -> None:
        super().__init__()
        self.n_routed_experts = 2
        self.experts = torch.nn.ModuleList([expert_type(4, 8) for _ in range(2)])

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return sum(expert(value) for expert in self.experts)


@pytest.mark.parametrize("expert_type", [ExpertMLP, SwiGLUExpertMLP])
def test_gradient_control_masks_and_rescales_hidden_channels(
    expert_type: type[torch.nn.Module],
) -> None:
    torch.manual_seed(23)
    reference = _ToyMoE(expert_type)
    controlled = copy.deepcopy(reference)
    control = install_fragment_gradient_control(
        controlled,
        rank=1,
        world_size=4,
        fragments=2,
        partition_strategy="interleaved",
    )
    value = torch.randn(7, 4)

    reference(value).square().sum().backward()
    controlled(value).square().sum().backward()

    assert control.fragment_id == 1
    assert control.replicas_per_fragment == 2
    assert control.expert_count == 2
    expected_channels = torch.tensor([1, 3, 5, 7])
    dropped_channels = torch.tensor([0, 2, 4, 6])
    for expected, actual in zip(reference.experts, controlled.experts, strict=True):
        for projection_name in ("up_proj", "gate_proj"):
            expected_projection = getattr(expected, projection_name, None)
            actual_projection = getattr(actual, projection_name, None)
            if expected_projection is None:
                assert actual_projection is None
                continue
            torch.testing.assert_close(
                actual_projection.weight.grad.index_select(0, expected_channels),
                2.0
                * expected_projection.weight.grad.index_select(0, expected_channels),
            )
            assert torch.count_nonzero(
                actual_projection.weight.grad.index_select(0, dropped_channels)
            ) == 0
        torch.testing.assert_close(
            actual.down_proj.weight.grad.index_select(1, expected_channels),
            2.0 * expected.down_proj.weight.grad.index_select(1, expected_channels),
        )
        assert torch.count_nonzero(
            actual.down_proj.weight.grad.index_select(1, dropped_channels)
        ) == 0

    control.remove()
    assert control.handles == []


def test_gradient_control_rejects_non_divisible_fragment_count() -> None:
    with pytest.raises(ValueError, match="divide world_size"):
        install_fragment_gradient_control(
            _ToyMoE(ExpertMLP),
            rank=0,
            world_size=4,
            fragments=3,
        )


def test_fragment_surrogate_forward_is_exact_with_exact_fragment_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MESH_SURROGATE_FORWARD_MODE", "grouped")
    torch.manual_seed(41)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        n_shared_experts=0,
        expert_ternary=False,
    )
    layer.install_surrogates(
        owned_experts={0, 1},
        owned_shared=None,
        surrogate_rank=4,
        shared_surrogate_rank=4,
    )
    layer.install_fragmented_surrogate_execution(
        fragments=2,
        fragment_id=0,
        partition_strategy="interleaved",
    )
    partition = build_fragment_partition(8, 2, strategy="interleaved")
    with torch.no_grad():
        for fragment_id, channels in enumerate(partition):
            for expert_id, expert in enumerate(layer.experts):
                layer._fragment_surr_down_bank[fragment_id, expert_id].copy_(
                    expert.up_proj.weight.index_select(0, channels).t()
                )
                layer._fragment_surr_up_bank[fragment_id, expert_id].copy_(
                    expert.down_proj.weight.index_select(1, channels).t()
                )
        layer.rebuild_remote_fragment_surrogate_cache()

    value = torch.randn(5, 4, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(5, -1)
    weights = torch.rand(5, 2, requires_grad=True)
    weights_normalized = weights / weights.sum(dim=-1, keepdim=True)
    actual = layer._forward_with_fragment_surrogates(
        value,
        indices,
        weights_normalized,
    )
    expected = sum(
        layer.experts[expert_id](value) * weights_normalized[:, expert_id : expert_id + 1]
        for expert_id in range(2)
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    actual.sum().backward()
    local_channels = partition[0]
    remote_channels = partition[1]
    for expert in layer.experts:
        assert torch.count_nonzero(
            expert.up_proj.weight.grad.index_select(0, remote_channels)
        ) == 0
        assert torch.count_nonzero(
            expert.down_proj.weight.grad.index_select(1, remote_channels)
        ) == 0
        assert torch.count_nonzero(
            expert.up_proj.weight.grad.index_select(0, local_channels)
        ) > 0


@pytest.mark.parametrize("blend", [0.0, 0.25, 1.0])
def test_fragment_forward_blend_preserves_local_gradient_and_router_value(
    monkeypatch: pytest.MonkeyPatch,
    blend: float,
) -> None:
    monkeypatch.setenv("MESH_SURROGATE_FORWARD_MODE", "grouped")
    torch.manual_seed(47)
    layer = MoELayer(
        d_model=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        n_shared_experts=0,
        expert_ternary=False,
    )
    layer.install_surrogates(
        owned_experts={0, 1},
        owned_shared=None,
        surrogate_rank=4,
        shared_surrogate_rank=4,
    )
    layer.install_fragmented_surrogate_execution(
        fragments=2,
        fragment_id=0,
        partition_strategy="interleaved",
        forward_blend=blend,
    )
    partition = build_fragment_partition(8, 2, strategy="interleaved")
    with torch.no_grad():
        for fragment_id, channels in enumerate(partition):
            for expert_id, expert in enumerate(layer.experts):
                layer._fragment_surr_down_bank[fragment_id, expert_id].copy_(
                    expert.up_proj.weight.index_select(0, channels).t()
                )
                layer._fragment_surr_up_bank[fragment_id, expert_id].copy_(
                    expert.down_proj.weight.index_select(1, channels).t()
                )
        # Make the local surrogate nonzero but deliberately different from the
        # real local fragment. The remote surrogate remains exact.
        layer._fragment_surr_down_bank[0].mul_(0.5)
        layer._fragment_surr_up_bank[0].mul_(0.75)
        layer.rebuild_remote_fragment_surrogate_cache()

    def local_surrogate_output(
        input_value: torch.Tensor,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.zeros_like(input_value)
        for expert_id in range(layer.n_routed_experts):
            hidden = torch.relu(
                input_value @ layer._fragment_surr_down_bank[0, expert_id]
            ).square()
            expert_output = hidden @ layer._fragment_surr_up_bank[0, expert_id]
            result = result + expert_output * route_weights[
                :, expert_id : expert_id + 1
            ]
        return result

    indices = torch.tensor([[0, 1]]).expand(5, -1)
    value = torch.randn(5, 4, requires_grad=True)
    route_logits = torch.randn(5, 2, requires_grad=True)
    weights = route_logits.softmax(dim=-1)
    output = layer._forward_with_fragment_surrogates(value, indices, weights)
    with torch.no_grad():
        expected_local = grouped_bmm_moe_fragment_forward(
            value.detach(),
            indices,
            weights.detach(),
            layer.experts,
            layer.n_routed_experts,
            partition[0],
        )
        expected_remote = grouped_bmm_moe_fragment_forward(
            value.detach(),
            indices,
            weights.detach(),
            layer.experts,
            layer.n_routed_experts,
            partition[1],
        )
        expected_local_surrogate = local_surrogate_output(
            value.detach(),
            weights.detach(),
        )
        torch.testing.assert_close(
            output.detach(),
            expected_remote
            + float(blend) * expected_local
            + (1.0 - float(blend)) * expected_local_surrogate,
        )
    output.sum().backward()

    actual_input_gradient = value.grad.detach().clone()
    actual_router_gradient = route_logits.grad.detach().clone()
    actual_parameter_gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in layer.named_parameters()
        if name.startswith("experts.") and parameter.grad is not None
    }

    for parameter in layer.parameters():
        parameter.grad = None
    local_value = value.detach().clone().requires_grad_(True)
    local_weights = weights.detach()
    local_output = grouped_bmm_moe_fragment_forward(
        local_value,
        indices,
        local_weights,
        layer.experts,
        layer.n_routed_experts,
        partition[0],
    )
    local_output.sum().backward()
    torch.testing.assert_close(actual_input_gradient, local_value.grad)
    for name, expected in actual_parameter_gradients.items():
        torch.testing.assert_close(
            expected,
            dict(layer.named_parameters())[name].grad,
            rtol=1e-2,
            atol=2e-3,
        )

    router_logits = route_logits.detach().clone().requires_grad_(True)
    router_weights = router_logits.softmax(dim=-1)
    router_local = grouped_bmm_moe_fragment_forward(
        value.detach(),
        indices,
        router_weights,
        layer.experts,
        layer.n_routed_experts,
        partition[0],
    )
    router_remote = grouped_bmm_moe_fragment_forward(
        value.detach(),
        indices,
        router_weights,
        layer.experts,
        layer.n_routed_experts,
        partition[1],
    )
    router_local_surrogate = local_surrogate_output(
        value.detach(),
        router_weights,
    )
    router_output = (
        router_remote
        + float(blend) * router_local
        + (1.0 - float(blend)) * router_local_surrogate
    )
    router_output.sum().backward()
    torch.testing.assert_close(actual_router_gradient, router_logits.grad)


def _masked_reference_gradient(
    gradient: torch.Tensor,
    *,
    rank: int,
    fragments: int,
    hidden_axis: int,
) -> torch.Tensor:
    mask = torch.zeros(gradient.shape[hidden_axis], dtype=gradient.dtype)
    mask[rank % fragments :: fragments] = 1
    shape = [1, 1]
    shape[hidden_axis] = int(mask.numel())
    result = gradient * mask.view(shape) * float(fragments)
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result / float(dist.get_world_size())


def _fragment_ddp_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(71)
        reference = _ToyMoE(ExpertMLP)
        controlled = copy.deepcopy(reference)
        install_fragment_gradient_control(
            controlled,
            rank=rank,
            world_size=world_size,
            fragments=2,
            partition_strategy="interleaved",
        )
        wrapped = DDP(
            controlled,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        inputs = []
        for microbatch in range(2):
            generator = torch.Generator().manual_seed(1000 + 10 * rank + microbatch)
            inputs.append(torch.randn(5, 4, generator=generator))

        for value in inputs:
            reference(value).square().mean().backward()
        with wrapped.no_sync():
            wrapped(inputs[0]).square().mean().backward()
        wrapped(inputs[1]).square().mean().backward()

        expected = copy.deepcopy(reference)
        for name, parameter in expected.named_parameters():
            source = dict(reference.named_parameters())[name]
            hidden_axis = 1 if name.endswith("down_proj.weight") else 0
            parameter.grad = _masked_reference_gradient(
                source.grad,
                rank=rank,
                fragments=2,
                hidden_axis=hidden_axis,
            )
        for name, parameter in controlled.named_parameters():
            expected_parameter = dict(expected.named_parameters())[name]
            torch.testing.assert_close(parameter.grad, expected_parameter.grad)

        torch.nn.utils.clip_grad_norm_(controlled.parameters(), max_norm=0.25)
        torch.nn.utils.clip_grad_norm_(expected.parameters(), max_norm=0.25)
        actual_optimizer = torch.optim.AdamW(
            controlled.parameters(),
            lr=1e-3,
            weight_decay=0.1,
        )
        expected_optimizer = torch.optim.AdamW(
            expected.parameters(),
            lr=1e-3,
            weight_decay=0.1,
        )
        actual_optimizer.step()
        expected_optimizer.step()
        for actual_parameter, expected_parameter in zip(
            controlled.parameters(),
            expected.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(actual_parameter, expected_parameter)
    finally:
        dist.destroy_process_group()


def _fragment_surrogate_exchange_worker(
    rank: int,
    world_size: int,
    init_file: str,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(83)
        layer = MoELayer(
            d_model=4,
            n_routed_experts=2,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            n_shared_experts=0,
        )
        runtime = install_fragment_surrogate_runtime(
            layer,
            rank=rank,
            world_size=world_size,
            fragments=2,
            surrogate_rank=2,
            calibration_ring_size=2,
        )
        generator = torch.Generator().manual_seed(900 + rank)
        value = torch.randn(32, 4, generator=generator)
        indices = torch.tensor([[0, 1]], dtype=torch.long).expand(32, -1)
        layer.append_calibration_sample(value, indices)
        report = refit_and_exchange_fragment_surrogates(
            layer,
            runtime=runtime,
            rank=rank,
            group=dist.group.WORLD,
            n_steps=1,
            max_tokens_per_expert=32,
            fit_batch_size=16,
        )
        assert report["fragment_surrogate_remote_rank"] == 2.0
        assert layer._fragment_remote_down_cache.shape == (2, 4, 2)
        checksum = torch.stack(
            (
                layer._fragment_surr_down_bank.float().sum(),
                layer._fragment_surr_up_bank.float().sum(),
            )
        )
        minimum = checksum.clone()
        maximum = checksum.clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        torch.testing.assert_close(minimum, maximum)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_gradient_control_matches_ddp_coowner_reference(tmp_path: Path) -> None:
    init_file = tmp_path / "fragment-ddp-init"
    init_file.touch()

    mp.spawn(
        _fragment_ddp_worker,
        args=(2, str(init_file)),
        nprocs=2,
        join=True,
    )


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_fragment_surrogate_exchange_publishes_canonical_bank(tmp_path: Path) -> None:
    init_file = tmp_path / "fragment-surrogate-init"
    init_file.touch()
    mp.spawn(
        _fragment_surrogate_exchange_worker,
        args=(2, str(init_file)),
        nprocs=2,
        join=True,
    )
