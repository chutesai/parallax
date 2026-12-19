"""CUDA parity tests for fused Block AttnRes."""

from __future__ import annotations

import pytest
import torch

from mesh.model.block_attn_res import BlockAttnRes


def test_nanprobe_can_leave_bar_uninstrumented(monkeypatch) -> None:
    from mesh.model.triton_block_attn_res import _gradprobe_enabled

    monkeypatch.setenv("MESH_NANPROBE", "1")
    monkeypatch.setenv("MESH_NANPROBE_BAR", "0")
    monkeypatch.setenv("MESH_BAR_GRADPROBE", "0")
    assert not _gradprobe_enabled()

    monkeypatch.setenv("MESH_BAR_GRADPROBE", "1")
    assert _gradprobe_enabled()


def test_triton_block_attn_res_can_be_disabled(monkeypatch) -> None:
    from mesh.model.triton_block_attn_res import triton_available

    monkeypatch.setenv("MESH_BAR_TRITON", "0")
    assert not triton_available()


def _has_triton_cuda() -> bool:
    try:
        from mesh.model.triton_block_attn_res import triton_available

        return triton_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_triton_cuda(), reason="requires CUDA + Triton")
def test_triton_block_attn_res_forward_backward_matches_reference() -> None:
    torch.manual_seed(7)
    bar = BlockAttnRes(d_model=32).cuda()
    ref_bar = BlockAttnRes(d_model=32).cuda()
    with torch.no_grad():
        bar.proj.weight.normal_(mean=0.0, std=0.15)
        bar.norm.weight.uniform_(0.75, 1.25)
        ref_bar.proj.weight.copy_(bar.proj.weight)
        ref_bar.norm.weight.copy_(bar.norm.weight)

    sources = [torch.randn(2, 5, 32, device="cuda", requires_grad=True) for _ in range(4)]
    partial = torch.randn(2, 5, 32, device="cuda", requires_grad=True)
    all_sources = [*sources, partial]
    ref_sources = [source.detach().clone().requires_grad_(True) for source in all_sources]

    fused = bar(sources, partial)
    weighted, _max_logit, denom = ref_bar.attend_stats(ref_sources)
    ref = ref_bar.stats_to_output(weighted, denom)
    torch.testing.assert_close(fused, ref, atol=2e-5, rtol=2e-5)

    grad = torch.randn_like(fused)
    fused.backward(grad)
    fused_source_grads = [source.grad.detach().clone() for source in all_sources]
    fused_q_grad = bar.proj.weight.grad.detach().clone()
    fused_gamma_grad = bar.norm.weight.grad.detach().clone()

    ref.backward(grad)
    ref_source_grads = [source.grad.detach().clone() for source in ref_sources]
    torch.testing.assert_close(ref_bar.proj.weight.grad, fused_q_grad, atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(ref_bar.norm.weight.grad, fused_gamma_grad, atol=3e-4, rtol=3e-4)
    for fused_grad, ref_grad in zip(fused_source_grads, ref_source_grads):
        torch.testing.assert_close(fused_grad, ref_grad, atol=3e-4, rtol=3e-4)


@pytest.mark.skipif(not _has_triton_cuda(), reason="requires CUDA + Triton")
def test_triton_block_attn_res_merge_matches_reference() -> None:
    torch.manual_seed(19)
    bar = BlockAttnRes(d_model=32).cuda()
    ref_bar = BlockAttnRes(d_model=32).cuda()
    with torch.no_grad():
        bar.proj.weight.normal_(mean=0.0, std=0.17)
        bar.norm.weight.uniform_(0.75, 1.25)
        ref_bar.proj.weight.copy_(bar.proj.weight)
        ref_bar.norm.weight.copy_(bar.norm.weight)

    blocks = [torch.randn(2, 5, 32, device="cuda", requires_grad=True) for _ in range(4)]
    partial = torch.randn(2, 5, 32, device="cuda", requires_grad=True)
    ref_blocks = [block.detach().clone().requires_grad_(True) for block in blocks]
    ref_partial = partial.detach().clone().requires_grad_(True)
    modules = torch.nn.ModuleList([bar])
    ref_modules = torch.nn.ModuleList([ref_bar])

    inter_weighted, inter_max, inter_denom = BlockAttnRes.batched_inter_stats(modules, blocks)
    ref_inter_weighted, ref_inter_max, ref_inter_denom = BlockAttnRes.batched_inter_stats(
        ref_modules, ref_blocks
    )
    fused = bar.merge_inter_stats_with_partial(
        inter_weighted[0], inter_max[0], inter_denom[0], partial
    )
    ref = ref_bar.merge_inter_stats_with_partial(
        ref_inter_weighted[0], ref_inter_max[0], ref_inter_denom[0], ref_partial
    )
    torch.testing.assert_close(fused, ref, atol=2e-5, rtol=2e-5)

    grad = torch.randn_like(fused)
    fused.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(bar.proj.weight.grad, ref_bar.proj.weight.grad, atol=4e-4, rtol=4e-4)
    torch.testing.assert_close(bar.norm.weight.grad, ref_bar.norm.weight.grad, atol=4e-4, rtol=4e-4)
    torch.testing.assert_close(partial.grad, ref_partial.grad, atol=4e-4, rtol=4e-4)
    for actual, expected in zip(blocks, ref_blocks):
        torch.testing.assert_close(actual.grad, expected.grad, atol=4e-4, rtol=4e-4)


@pytest.mark.skipif(not _has_triton_cuda(), reason="requires CUDA + Triton")
def test_triton_batched_inter_stats_matches_reference() -> None:
    def reference_inter_stats(
        modules: torch.nn.ModuleList, blocks: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = modules[0].norm.eps
        queries = torch.stack(
            [
                module.proj.weight.squeeze(0).float() * module.norm.weight.float()
                for module in modules
            ],
            dim=0,
        )
        max_logit: torch.Tensor | None = None
        logits_by_block = []
        for block in blocks:
            normed = block.float() * torch.rsqrt(
                block.float().pow(2).mean(dim=-1, keepdim=True) + eps
            )
            logits = torch.einsum("ld,btd->lbt", queries, normed)
            logits_by_block.append(logits)
            max_logit = logits if max_logit is None else torch.maximum(max_logit, logits)
        assert max_logit is not None

        denom = torch.zeros_like(max_logit)
        weighted = torch.zeros(
            len(modules),
            *blocks[0].shape,
            device=blocks[0].device,
            dtype=blocks[0].dtype,
        )
        for logits, block in zip(logits_by_block, blocks):
            weight = torch.exp(logits - max_logit)
            denom = denom + weight
            weighted = weighted + block.unsqueeze(0) * weight.unsqueeze(-1).to(block.dtype)
        return weighted, max_logit, denom

    torch.manual_seed(31)
    modules = torch.nn.ModuleList([BlockAttnRes(32).cuda() for _ in range(4)])
    ref_modules = torch.nn.ModuleList([BlockAttnRes(32).cuda() for _ in range(4)])
    for module, ref_module in zip(modules, ref_modules):
        with torch.no_grad():
            module.proj.weight.normal_(0.0, 0.13)
            module.norm.weight.uniform_(0.75, 1.25)
            ref_module.proj.weight.copy_(module.proj.weight)
            ref_module.norm.weight.copy_(module.norm.weight)

    blocks = [torch.randn(2, 7, 32, device="cuda", requires_grad=True) for _ in range(5)]
    ref_blocks = [block.detach().clone().requires_grad_(True) for block in blocks]
    fused = BlockAttnRes.batched_inter_stats(modules, blocks)
    ref = reference_inter_stats(ref_modules, ref_blocks)
    for fused_value, ref_value in zip(fused, ref):
        torch.testing.assert_close(fused_value, ref_value, atol=3e-5, rtol=3e-5)

    loss = sum(value.float().square().mean() for value in fused)
    ref_loss = sum(value.float().square().mean() for value in ref)
    loss.backward()
    ref_loss.backward()
    for module, ref_module in zip(modules, ref_modules):
        torch.testing.assert_close(
            module.proj.weight.grad,
            ref_module.proj.weight.grad,
            atol=5e-4,
            rtol=5e-4,
        )
        torch.testing.assert_close(
            module.norm.weight.grad,
            ref_module.norm.weight.grad,
            atol=5e-4,
            rtol=5e-4,
        )
    for actual, expected in zip(blocks, ref_blocks):
        torch.testing.assert_close(actual.grad, expected.grad, atol=5e-4, rtol=5e-4)


@pytest.mark.skipif(not _has_triton_cuda(), reason="requires CUDA + Triton")
def test_triton_batched_inter_stats_split_matches_combined(monkeypatch) -> None:
    """The launch-count optimization must preserve the combined BAR VJP."""
    torch.manual_seed(47)
    layer_count = 32
    source_count = 32
    d_model = 1_024
    modules = torch.nn.ModuleList(
        [BlockAttnRes(d_model).cuda().to(torch.bfloat16) for _ in range(layer_count)]
    )
    split_modules = torch.nn.ModuleList(
        [BlockAttnRes(d_model).cuda().to(torch.bfloat16) for _ in range(layer_count)]
    )
    with torch.no_grad():
        for module, split_module in zip(modules, split_modules):
            module.proj.weight.normal_(0.0, 0.02)
            module.norm.weight.uniform_(0.75, 1.25)
            split_module.load_state_dict(module.state_dict())

    blocks = [
        torch.randn(1, 64, d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(source_count)
    ]
    split_blocks = [block.detach().clone().requires_grad_(True) for block in blocks]

    monkeypatch.setenv("MESH_BAR_SPLIT_OUTPUTS", "0")
    combined = BlockAttnRes.batched_inter_stats(modules, blocks)
    monkeypatch.setenv("MESH_BAR_SPLIT_OUTPUTS", "1")
    split = BlockAttnRes.batched_inter_stats(split_modules, split_blocks)

    for combined_group, split_group in zip(combined, split):
        for combined_value, split_value in zip(combined_group, split_group):
            torch.testing.assert_close(combined_value, split_value, atol=3e-5, rtol=3e-5)

    combined_loss = sum(
        value.float().square().mean() for group in combined for value in group
    )
    split_loss = sum(value.float().square().mean() for group in split for value in group)
    combined_loss.backward()
    split_loss.backward()

    for module, split_module in zip(modules, split_modules):
        torch.testing.assert_close(
            module.proj.weight.grad,
            split_module.proj.weight.grad,
            atol=5e-4,
            rtol=5e-4,
        )
        torch.testing.assert_close(
            module.norm.weight.grad,
            split_module.norm.weight.grad,
            atol=5e-4,
            rtol=5e-4,
        )
    for block, split_block in zip(blocks, split_blocks):
        torch.testing.assert_close(block.grad, split_block.grad, atol=5e-4, rtol=5e-4)
