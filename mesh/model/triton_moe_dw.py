"""Experimental Triton dW kernels for owned routed experts.

These kernels accumulate expert weight gradients directly from the grouped MoE
layout into staging buffers. They avoid the current fallback's padded
``batch_*`` tensors and per-chunk ``torch.bmm`` calls.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional CUDA dependency
    triton = None
    tl = None
    HAS_TRITON = False


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


if HAS_TRITON:

    @triton.jit
    def _dw_up_kernel(
        x_ptr,
        gh_ptr,
        offsets_ptr,
        counts_ptr,
        staging_ptr,
        d_model: tl.constexpr,
        inter: tl.constexpr,
        stride_xm: tl.constexpr,
        stride_xd: tl.constexpr,
        stride_ghm: tl.constexpr,
        stride_ghd: tl.constexpr,
        stride_se: tl.constexpr,
        stride_sd: tl.constexpr,
        stride_sh: tl.constexpr,
        max_count: tl.constexpr,
        dynamic_k: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        expert = tl.program_id(0)
        block_d = tl.program_id(1)
        block_h = tl.program_id(2)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_h = block_h * BLOCK_H + tl.arange(0, BLOCK_H)
        start = tl.load(offsets_ptr + expert)
        count = tl.load(counts_ptr + expert)

        acc = tl.zeros((BLOCK_D, BLOCK_H), dtype=tl.float32)
        if dynamic_k:
            t0 = 0
            while t0 < count:
                offs_t = t0 + tl.arange(0, BLOCK_T)
                rows = start + offs_t
                mask_t = offs_t < count
                x = tl.load(
                    x_ptr + rows[None, :] * stride_xm + offs_d[:, None] * stride_xd,
                    mask=(offs_d[:, None] < d_model) & mask_t[None, :],
                    other=0.0,
                )
                gh = tl.load(
                    gh_ptr + rows[:, None] * stride_ghm + offs_h[None, :] * stride_ghd,
                    mask=mask_t[:, None] & (offs_h[None, :] < inter),
                    other=0.0,
                )
                acc += tl.dot(x, gh)
                t0 += BLOCK_T
        else:
            for t0 in range(0, max_count, BLOCK_T):
                offs_t = t0 + tl.arange(0, BLOCK_T)
                rows = start + offs_t
                mask_t = offs_t < count
                x = tl.load(
                    x_ptr + rows[None, :] * stride_xm + offs_d[:, None] * stride_xd,
                    mask=(offs_d[:, None] < d_model) & mask_t[None, :],
                    other=0.0,
                )
                gh = tl.load(
                    gh_ptr + rows[:, None] * stride_ghm + offs_h[None, :] * stride_ghd,
                    mask=mask_t[:, None] & (offs_h[None, :] < inter),
                    other=0.0,
                )
                acc += tl.dot(x, gh)

        ptrs = (
            staging_ptr
            + expert * stride_se
            + offs_d[:, None] * stride_sd
            + offs_h[None, :] * stride_sh
        )
        mask = (offs_d[:, None] < d_model) & (offs_h[None, :] < inter)
        old = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptrs, (old + acc).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dw_down_kernel(
        ha_ptr,
        gd_ptr,
        offsets_ptr,
        counts_ptr,
        staging_ptr,
        inter: tl.constexpr,
        d_model: tl.constexpr,
        stride_ham: tl.constexpr,
        stride_had: tl.constexpr,
        stride_gdm: tl.constexpr,
        stride_gdd: tl.constexpr,
        stride_se: tl.constexpr,
        stride_sh: tl.constexpr,
        stride_sd: tl.constexpr,
        max_count: tl.constexpr,
        dynamic_k: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        expert = tl.program_id(0)
        block_h = tl.program_id(1)
        block_d = tl.program_id(2)
        offs_h = block_h * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_d = block_d * BLOCK_D + tl.arange(0, BLOCK_D)
        start = tl.load(offsets_ptr + expert)
        count = tl.load(counts_ptr + expert)

        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        if dynamic_k:
            t0 = 0
            while t0 < count:
                offs_t = t0 + tl.arange(0, BLOCK_T)
                rows = start + offs_t
                mask_t = offs_t < count
                ha = tl.load(
                    ha_ptr + rows[None, :] * stride_ham + offs_h[:, None] * stride_had,
                    mask=(offs_h[:, None] < inter) & mask_t[None, :],
                    other=0.0,
                )
                gd = tl.load(
                    gd_ptr + rows[:, None] * stride_gdm + offs_d[None, :] * stride_gdd,
                    mask=mask_t[:, None] & (offs_d[None, :] < d_model),
                    other=0.0,
                )
                acc += tl.dot(ha, gd)
                t0 += BLOCK_T
        else:
            for t0 in range(0, max_count, BLOCK_T):
                offs_t = t0 + tl.arange(0, BLOCK_T)
                rows = start + offs_t
                mask_t = offs_t < count
                ha = tl.load(
                    ha_ptr + rows[None, :] * stride_ham + offs_h[:, None] * stride_had,
                    mask=(offs_h[:, None] < inter) & mask_t[None, :],
                    other=0.0,
                )
                gd = tl.load(
                    gd_ptr + rows[:, None] * stride_gdm + offs_d[None, :] * stride_gdd,
                    mask=mask_t[:, None] & (offs_d[None, :] < d_model),
                    other=0.0,
                )
                acc += tl.dot(ha, gd)

        ptrs = (
            staging_ptr
            + expert * stride_se
            + offs_h[:, None] * stride_sh
            + offs_d[None, :] * stride_sd
        )
        mask = (offs_h[:, None] < inter) & (offs_d[None, :] < d_model)
        old = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptrs, (old + acc).to(tl.bfloat16), mask=mask)


def accumulate_owned_dw(
    sorted_input: torch.Tensor,
    grad_h: torch.Tensor,
    grad_down: torch.Tensor,
    h_activated: torch.Tensor,
    expert_offsets: torch.Tensor,
    expert_counts: torch.Tensor,
    staging_up: torch.Tensor,
    staging_down: torch.Tensor,
) -> bool:
    """Accumulate dW into staging buffers.

    ``staging_up`` layout is ``(E, d_model, intermediate)``.
    ``staging_down`` layout is ``(E, intermediate, d_model)``.
    """
    if not HAS_TRITON:
        return False
    tensors = (
        sorted_input,
        grad_h,
        grad_down,
        h_activated,
        expert_offsets,
        expert_counts,
        staging_up,
        staging_down,
    )
    if not all(t.is_cuda for t in tensors):
        return False
    if (
        sorted_input.dim() != 2
        or grad_h.dim() != 2
        or grad_down.dim() != 2
        or h_activated.dim() != 2
    ):
        return False
    if staging_up.dim() != 3 or staging_down.dim() != 3:
        return False

    sorted_input = sorted_input.contiguous()
    grad_h = grad_h.contiguous()
    grad_down = grad_down.contiguous()
    h_activated = h_activated.contiguous()
    expert_offsets = expert_offsets.contiguous()
    expert_counts = expert_counts.contiguous()

    n_experts = int(staging_up.shape[0])
    d_model = int(staging_up.shape[1])
    inter = int(staging_up.shape[2])
    if staging_down.shape != (n_experts, inter, d_model):
        return False
    if sorted_input.shape[1] != d_model or grad_down.shape[1] != d_model:
        return False
    if grad_h.shape[1] != inter or h_activated.shape[1] != inter:
        return False

    block_d = _env_int("MESH_TRITON_DW_BLOCK_D", 64)
    block_h = _env_int("MESH_TRITON_DW_BLOCK_H", 64)
    block_t = _env_int("MESH_TRITON_DW_BLOCK_T", 64)
    num_warps = _env_int("MESH_TRITON_DW_NUM_WARPS", 4)
    num_stages = _env_int("MESH_TRITON_DW_NUM_STAGES", 3)
    dynamic_k = os.getenv("MESH_TRITON_DW_DYNAMIC_K", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    max_count = 1 if dynamic_k else int(expert_counts.max().item()) if expert_counts.numel() else 0
    if max_count <= 0:
        return True
    _dw_up_kernel[(n_experts, triton.cdiv(d_model, block_d), triton.cdiv(inter, block_h))](
        sorted_input,
        grad_h,
        expert_offsets,
        expert_counts,
        staging_up,
        d_model,
        inter,
        sorted_input.stride(0),
        sorted_input.stride(1),
        grad_h.stride(0),
        grad_h.stride(1),
        staging_up.stride(0),
        staging_up.stride(1),
        staging_up.stride(2),
        max_count,
        dynamic_k,
        BLOCK_D=block_d,
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _dw_down_kernel[(n_experts, triton.cdiv(inter, block_h), triton.cdiv(d_model, block_d))](
        h_activated,
        grad_down,
        expert_offsets,
        expert_counts,
        staging_down,
        inter,
        d_model,
        h_activated.stride(0),
        h_activated.stride(1),
        grad_down.stride(0),
        grad_down.stride(1),
        staging_down.stride(0),
        staging_down.stride(1),
        staging_down.stride(2),
        max_count,
        dynamic_k,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BLOCK_T=block_t,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return True
