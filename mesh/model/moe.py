"""Mixture-of-Experts layer with router dispatch, shared experts, and extract/inject API.

This is the core MoE block used in the hybrid Nemotron-3 architecture. Each MoE layer:
1. Routes tokens to top-k routed experts via the sigmoid router.
2. Applies all shared experts to every token.
3. Combines outputs with a residual connection.

Supports optional LatentMoE mode (Nemotron-3 Super): when latent_dim is set,
routing and expert computation happen in a projected latent space while shared
experts remain in the full d_model space.

The extract/inject API enables EGGROLL's tiered worker system: expert breeders
can evolve individual experts in isolation using cached activations.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Optional

import torch
import torch.nn as nn
import torch.distributed as dist

from mesh.model.expert import ExpertMLP
from mesh.model.hash_router import HashRouterSpec
from mesh.model.hash_router import get_token_context as _hash_token_context
from mesh.model.router import SigmoidRouter

logger = logging.getLogger(__name__)

try:
    from mesh.model.moe_deepgemm import (
        HAS_DEEPGEMM,
        DeepGEMMExpertCache,
        deepgemm_moe_forward,
        deepgemm_moe_forward_train,
        deepgemm_owned_forward,
    )
except ImportError:
    HAS_DEEPGEMM = False

## Grouped BMM (moe_grouped.py) exists but is not used in dispatch.
## Benchmarking showed the Python-level scatter/gather overhead makes it
## slower than the per-expert loop (14.6ms vs 5.5ms on 4090).
## torch.compile on the existing all-at-once bmm path is the real win (2.4ms).
## Kept for future Triton kernel work.
HAS_GROUPED_BMM = False

try:
    import deep_ep

    HAS_DEEP_EP = True
    DeepEPElasticBuffer = getattr(deep_ep, "ElasticBuffer", None)
except ImportError:
    HAS_DEEP_EP = False
    DeepEPElasticBuffer = None


class _ScaleInputGradient(torch.autograd.Function):
    """Identity forward with a configurable input-gradient multiplier."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output.mul(ctx.scale), None


def scale_input_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    if not x.requires_grad or abs(float(scale) - 1.0) < 1e-12:
        return x
    return _ScaleInputGradient.apply(x, float(scale))


class _BatchOwnedSTE(torch.autograd.Function):
    """Batch STE for all owned experts in a MoE layer.

    Wraps the stacked W_up/W_down weight cache with a single autograd node.
    Forward: identity (returns W_up, W_down unchanged).
    Backward: one bulk non-blocking D2H per projection to CPU pinned staging.

    This replaces ~256 per-expert synchronous D2H copies with 2 bulk async copies
    per layer. Zero GPU overhead — D2H runs on a dedicated stream, overlapping
    with backward computation on the default stream.
    """

    @staticmethod
    def forward(
        ctx,
        dummy,
        W_up,
        W_down,
        staging_up,
        staging_down,
        d2h_stream,
        d2h_event,
        dirty_flag_holder,
    ):
        ctx.staging_up = staging_up
        ctx.staging_down = staging_down
        ctx.d2h_stream = d2h_stream
        ctx.d2h_event = d2h_event
        ctx.dirty_flag_holder = dirty_flag_holder  # list[bool], set [0]=True in backward
        # Return W_up, W_down with requires_grad=True (inherited from dummy)
        return W_up, W_down

    @staticmethod
    def backward(ctx, grad_W_up, grad_W_down):
        d2h_stream = ctx.d2h_stream
        if grad_W_up is not None:
            d2h_stream.wait_stream(torch.cuda.current_stream(grad_W_up.device))
            with torch.cuda.stream(d2h_stream):
                ctx.staging_up.add_(grad_W_up)
                if grad_W_down is not None:
                    ctx.staging_down.add_(grad_W_down)
            ctx.d2h_event.record(d2h_stream)
            ctx.dirty_flag_holder[0] = True
        # dummy is a plain tensor (not nn.Parameter), so DDP doesn't track it.
        # Return None for all inputs — gradients go to CPU via staging.
        return None, None, None, None, None, None, None, None


def _batch_dequant(packed_stack, alpha_stack, out_features, in_features):
    """Batch-dequantize stacked packed ternary weights.

    Args:
        packed_stack: (n_experts, out_features, ceil(in_features/4)) uint8
        alpha_stack: (n_experts,) float32 scales
        out_features: original output dimension
        in_features: original input dimension

    Returns:
        (n_experts, in_features, out_features) bf16 — transposed for bmm layout (d_in, hidden)
    """
    from mesh.model.packed_ternary import unpack_ternary

    n = packed_stack.shape[0]
    result = torch.empty(
        n, in_features, out_features, dtype=torch.bfloat16, device=packed_stack.device
    )
    for i in range(n):
        w_int8 = unpack_ternary(packed_stack[i], out_features, in_features)
        result[i] = (w_int8.to(torch.bfloat16) * alpha_stack[i].to(torch.bfloat16)).T
    return result


class _LazyDequantOwnedBMM(torch.autograd.Function):
    """Lazy-dequant owned expert BMM: saves packed uint8 instead of bf16 weights.

    Replaces _BatchOwnedSTE + _owned_expert_bmm_core. The key insight: packed
    ternary weights are ~8x smaller than dequantized bf16. By saving packed refs
    and re-dequantizing on backward, we save ~468MB per MoE layer (16.8GB across
    36 layers) at ~0.1% compute cost.

    Forward: dequantize → scatter → bmm(up) → relu² → bmm(down) → gather → weight
    Backward: re-dequantize → recompute h → compute grads → D2H staging

    Saved for backward (per layer, 128 owned experts):
      packed_up/down: ~56MB (uint8)     vs old: 468MB (bf16 weight cache)
      padded_x, h:   ~2MB (small)       intermediate activations
      layout tensors: ~0.1MB            indices, weights, etc.
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,
        sorted_tids,
        sorted_wts,
        g_eids,
        group_idx,
        within_pos,
        n_groups,
        max_g,
        # Full stacked packed data (for re-dequant in backward)
        packed_up_all,
        alpha_up_all,
        packed_down_all,
        alpha_down_all,
        # Global→local mapping for this chunk's expert IDs
        local_eids,
        # Shape info for dequant
        out_features_up,
        in_features_up,
        out_features_down,
        in_features_down,
        # D2H staging (None if not training or no stream)
        staging_up,
        staging_down,
        d2h_stream,
        d2h_event,
        dirty_flag_holder,
        n_owned_total,
    ):
        d = expert_input.shape[1]

        # Dequantize only the experts needed for this chunk
        W_up_sel = _batch_dequant(
            packed_up_all[local_eids],
            alpha_up_all[local_eids],
            out_features_up,
            in_features_up,
        )
        W_down_sel = _batch_dequant(
            packed_down_all[local_eids],
            alpha_down_all[local_eids],
            out_features_down,
            in_features_down,
        )

        # Scatter → BMM → relu² → BMM → gather
        padded_x = torch.zeros(
            n_groups, max_g, d, dtype=expert_input.dtype, device=expert_input.device
        )
        padded_x[group_idx, within_pos] = expert_input[sorted_tids]

        h = torch.bmm(padded_x, W_up_sel)
        h = torch.relu(h) ** 2
        padded_out = torch.bmm(h, W_down_sel)

        out = padded_out[group_idx, within_pos]
        weighted = out * sorted_wts.unsqueeze(1).to(out.dtype)
        routed_out = torch.zeros_like(expert_input)
        routed_out.index_add_(0, sorted_tids, weighted)

        # Save for backward: packed refs (small) + intermediates (small)
        # NOT saving W_up_sel/W_down_sel (468MB total across chunks) — re-dequant instead
        # out is saved for router weight gradient (tiny: n_assignments × d)
        ctx.save_for_backward(
            expert_input,
            sorted_tids,
            sorted_wts,
            g_eids,
            group_idx,
            within_pos,
            packed_up_all,
            alpha_up_all,
            packed_down_all,
            alpha_down_all,
            local_eids,
            padded_x,
            h,
            out,
        )
        ctx.n_groups = n_groups
        ctx.max_g = max_g
        ctx.shape_info = (
            out_features_up,
            in_features_up,
            out_features_down,
            in_features_down,
        )
        ctx.staging_up = staging_up
        ctx.staging_down = staging_down
        ctx.d2h_stream = d2h_stream
        ctx.d2h_event = d2h_event
        ctx.dirty_flag_holder = dirty_flag_holder
        ctx.n_owned_total = n_owned_total

        return routed_out

    @staticmethod
    def backward(ctx, grad_routed_out):
        (
            expert_input,
            sorted_tids,
            sorted_wts,
            g_eids,
            group_idx,
            within_pos,
            packed_up_all,
            alpha_up_all,
            packed_down_all,
            alpha_down_all,
            local_eids,
            padded_x,
            h,
            out,
        ) = ctx.saved_tensors
        n_groups = ctx.n_groups
        max_g = ctx.max_g
        out_up, in_up, out_down, in_down = ctx.shape_info

        # Custom Function backward runs outside autocast, so saved tensors may
        # have mixed dtypes (autocast promotes bmm inputs to bf16 in forward,
        # but saves other tensors in original float32). Force bf16 for all
        # backward compute — matches forward precision and keeps bmm consistent.
        compute_dtype = torch.bfloat16
        grad_routed_out = grad_routed_out.to(compute_dtype)
        padded_x = padded_x.to(compute_dtype)
        h = h.to(compute_dtype)
        out = out.to(compute_dtype)
        sorted_wts = sorted_wts.to(compute_dtype)

        # Re-dequantize weights from packed uint8 (~0.1% of layer compute)
        W_up_sel = _batch_dequant(
            packed_up_all[local_eids], alpha_up_all[local_eids], out_up, in_up
        )
        W_down_sel = _batch_dequant(
            packed_down_all[local_eids], alpha_down_all[local_eids], out_down, in_down
        )

        # Reverse gather: get per-assignment grad from grad_routed_out
        d = expert_input.shape[1]
        grad_weighted = grad_routed_out[sorted_tids]  # (n_assignments, d)

        # Router weight gradient: d(loss)/d(sorted_wts)
        # Forward: weighted = out * sorted_wts → index_add into routed_out
        # Backward: grad_sorted_wts = (grad_weighted * out).sum(dim=1)
        grad_sorted_wts = (grad_weighted * out).sum(dim=-1)

        # Expert input gradient: chain through the weighting
        grad_out = grad_weighted * sorted_wts.unsqueeze(1)

        # Un-scatter into padded layout
        grad_padded_out = torch.zeros(
            n_groups, max_g, d, dtype=grad_out.dtype, device=grad_out.device
        )
        grad_padded_out[group_idx, within_pos] = grad_out

        # Backward through bmm(h, W_down_sel) → padded_out
        # grad_h = grad_padded_out @ W_down_sel^T
        grad_h = torch.bmm(grad_padded_out, W_down_sel.transpose(-1, -2))
        # grad_W_down_sel = h^T @ grad_padded_out
        grad_W_down_sel = torch.bmm(h.transpose(-1, -2), grad_padded_out)

        # Backward through relu(z)² where z = bmm(padded_x, W_up_sel), h = relu(z)²
        # dh/dz = 2 * relu(z) = 2 * sqrt(h) (since h = relu(z)² ≥ 0)
        # Use h directly: grad_z = grad_h * 2 * sqrt(h), but sqrt(0)=0 so safe
        relu_z = torch.sqrt(h)  # relu(z) = sqrt(relu(z)²)
        grad_z = grad_h * 2.0 * relu_z

        # Backward through bmm(padded_x, W_up_sel) → z
        # grad_padded_x = grad_z @ W_up_sel^T
        grad_padded_x = torch.bmm(grad_z, W_up_sel.transpose(-1, -2))
        # grad_W_up_sel = padded_x^T @ grad_z
        grad_W_up_sel = torch.bmm(padded_x.transpose(-1, -2), grad_z)

        # D2H: copy this chunk's weight grads to their slice in CPU staging.
        # Each chunk writes non-overlapping local_eids, so no accumulation conflict.
        # No full-size (n_owned, d, hidden) grad tensor needed — saves 468MB.
        if ctx.staging_up is not None and ctx.d2h_stream is not None:
            d2h_stream = ctx.d2h_stream
            d2h_stream.wait_stream(torch.cuda.current_stream(grad_W_up_sel.device))
            with torch.cuda.stream(d2h_stream):
                # Accumulate this chunk's weight grads into staging via index_add_.
                # (Fancy indexing creates a copy, so .add_() wouldn't write back.)
                ctx.staging_up.index_add_(0, local_eids, grad_W_up_sel)
                ctx.staging_down.index_add_(0, local_eids, grad_W_down_sel)
            ctx.d2h_event.record(d2h_stream)
            ctx.dirty_flag_holder[0] = True

        # Backward through scatter: grad_expert_input via index_add
        grad_expert_input = torch.zeros_like(expert_input)
        grad_expert_input_from_pad = grad_padded_x[group_idx, within_pos]
        grad_expert_input.index_add_(0, sorted_tids, grad_expert_input_from_pad)

        # Args: expert_input, sorted_tids, sorted_wts, g_eids, group_idx,
        #        within_pos, n_groups, max_g, packed_up_all, alpha_up_all,
        #        packed_down_all, alpha_down_all, local_eids, out_features_up,
        #        in_features_up, out_features_down, in_features_down,
        #        staging_up, staging_down, d2h_stream, d2h_event,
        #        dirty_flag_holder, n_owned_total
        return (grad_expert_input, None, grad_sorted_wts) + (None,) * 20


def _owned_expert_bmm_core(
    expert_input: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    sorted_tids: torch.Tensor,
    sorted_wts: torch.Tensor,
    g_eids: torch.Tensor,
    group_idx: torch.Tensor,
    within_pos: torch.Tensor,
    n_groups: int,
    max_g: int,
) -> torch.Tensor:
    """Pure-tensor compute core for owned-expert dispatch — fully compilable.

    No .item() calls or CPU-GPU syncs. Takes pre-computed layout tensors
    (group_idx, within_pos) and shape ints (n_groups, max_g) from the caller.
    Runs: scatter → bmm(up) → relu² → bmm(down) → gather → weight → index_add_.
    """
    d = expert_input.shape[1]
    routed_out = torch.zeros_like(expert_input)

    padded_x = torch.zeros(n_groups, max_g, d, dtype=expert_input.dtype, device=expert_input.device)
    padded_x[group_idx, within_pos] = expert_input[sorted_tids]

    W_up_sel = W_up[g_eids]
    W_down_sel = W_down[g_eids]

    h = torch.bmm(padded_x, W_up_sel)
    h = torch.relu(h) ** 2
    padded_out = torch.bmm(h, W_down_sel)

    out = padded_out[group_idx, within_pos]
    weighted = out * sorted_wts.unsqueeze(1).to(out.dtype)
    routed_out.index_add_(0, sorted_tids, weighted)

    return routed_out


# ── Differentiable All-to-All (fallback when DeepEP unavailable) ───────────


class _AllToAll(torch.autograd.Function):
    """Differentiable all-to-all: backward performs inverse all-to-all."""

    @staticmethod
    def forward(ctx, x, output_split_sizes, input_split_sizes, group):
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        out = torch.empty(
            sum(output_split_sizes),
            x.shape[1],
            dtype=x.dtype,
            device=x.device,
        )
        dist.all_to_all_single(
            out,
            x,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        # Inverse: swap input/output split sizes
        grad_input = torch.empty(
            sum(ctx.input_split_sizes),
            grad_output.shape[1],
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
        dist.all_to_all_single(
            grad_input,
            grad_output,
            output_split_sizes=ctx.input_split_sizes,
            input_split_sizes=ctx.output_split_sizes,
            group=ctx.group,
        )
        return grad_input, None, None, None


class _DeepEPDispatch(torch.autograd.Function):
    """Autograd wrapper: DeepEP dispatch backward is DeepEP combine."""

    @staticmethod
    def forward(ctx, x, topk_idx, topk_weights, ep_buffer, num_experts, max_tokens, alignment):
        recv_x, recv_topk_idx, recv_topk_weights, handle, event = ep_buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            num_max_tokens_per_rank=max_tokens,
            expert_alignment=alignment,
            async_with_compute_stream=True,
            do_expand=True,
        )
        event.current_stream_wait()
        ep_buffer._mesh_last_handle = handle
        ctx.ep_buffer = ep_buffer
        ctx.handle = handle
        return recv_x, recv_topk_idx, recv_topk_weights

    @staticmethod
    def backward(ctx, grad_recv_x, _grad_recv_topk_idx, grad_recv_topk_weights):
        grad_x, grad_topk_weights, event = ctx.ep_buffer.combine(
            grad_recv_x,
            handle=ctx.handle,
            topk_weights=grad_recv_topk_weights,
            async_with_compute_stream=True,
        )
        event.current_stream_wait()
        return grad_x, None, grad_topk_weights, None, None, None, None


class _DeepEPCombine(torch.autograd.Function):
    """Autograd wrapper: DeepEP combine backward is DeepEP dispatch."""

    @staticmethod
    def forward(ctx, x, ep_buffer, handle):
        combined_x, _combined_weights, event = ep_buffer.combine(
            x,
            handle=handle,
            async_with_compute_stream=True,
        )
        event.current_stream_wait()
        ctx.ep_buffer = ep_buffer
        ctx.handle = handle
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        grad_x, _topk_idx, _topk_weights, _handle, event = ctx.ep_buffer.dispatch(
            grad_combined_x,
            handle=ctx.handle,
            async_with_compute_stream=True,
        )
        event.current_stream_wait()
        return grad_x, None, None


class _SurrogateView:
    """Lightweight view into a stacked surrogate buffer for a single expert.

    Provides named_parameters(), __call__(), and fit_from_data() so that
    existing code accessing layer._surrogates[idx] continues to work.
    The yielded parameter tensors are views into the parent buffer —
    writes via .data.copy_() or .data.add_() go through to the stacked storage.
    """

    def __init__(
        self,
        W_down_slice: torch.Tensor,
        W_up_slice: torch.Tensor,
        gain_slice: torch.Tensor | None = None,
        offset_slice: torch.Tensor | None = None,
    ):
        # W_down_slice: (d, rank) view into _surr_W_down_buf[idx]
        # W_up_slice: (rank, d) view into _surr_W_up_buf[idx]
        self._W_down_slice = W_down_slice
        self._W_up_slice = W_up_slice
        self._gain_slice = gain_slice
        self._offset_slice = offset_slice
        # Create persistent param-like views: down_proj.weight is (rank, d), up_proj.weight is (d, rank)
        # .T is a view — mutations propagate to the buffer.
        self._down_param = W_down_slice.T  # (rank, d) — matches nn.Linear(d, rank).weight shape
        self._up_param = W_up_slice.T  # (d, rank) — matches nn.Linear(rank, d).weight shape

    def named_parameters(self):
        """Yield (name, tensor) matching SurrogateExpert's parameter names."""
        yield ("down_proj.weight", self._down_param)
        yield ("up_proj.weight", self._up_param)
        if self._gain_slice is not None:
            yield ("gain", self._gain_slice)
            yield ("offset", self._offset_slice)

    def parameters(self):
        """Yield parameter tensors."""
        yield self._down_param
        yield self._up_param
        if self._gain_slice is not None:
            yield self._gain_slice
            yield self._offset_slice

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Inline surrogate forward: x @ W_down → relu² → @ W_up."""
        output = torch.relu(x @ self._W_down_slice) ** 2 @ self._W_up_slice
        if self._gain_slice is not None:
            output = output * self._gain_slice + self._offset_slice
        return output

    def fit_from_data(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        n_steps: int = 30,
        lr: float = 1e-3,
        real_expert=None,
        output_grads=None,
        vjp_beta: float = 0.5,
    ):
        """Fit surrogate via temporary SurrogateExpert, copy results back to buffer."""
        from mesh.runtime.composer.surrogate import fit_surrogate_inplace

        fit_surrogate_inplace(
            self._W_down_slice,
            self._W_up_slice,
            inputs,
            targets,
            gain_slice=self._gain_slice,
            offset_slice=self._offset_slice,
            n_steps=n_steps,
            lr=lr,
            real_expert=real_expert,
            output_grads=output_grads,
            vjp_beta=vjp_beta,
        )


class SurrogateWeightStore:
    """Drop-in replacement for nn.ModuleList[SurrogateExpert].

    Wraps two stacked buffers (_surr_W_down_buf, _surr_W_up_buf) registered on
    the parent MoE module. Provides __getitem__, __len__, __bool__, __iter__,
    and parameters() for compatibility with existing code.
    """

    def __init__(
        self,
        moe_module: nn.Module,
        down_attr: str,
        up_attr: str,
        n: int,
        gain_attr: str | None = None,
        offset_attr: str | None = None,
    ):
        self._moe = moe_module
        self._down_attr = down_attr
        self._up_attr = up_attr
        self._gain_attr = gain_attr
        self._offset_attr = offset_attr
        self._n = n

    @property
    def _W_down(self) -> torch.Tensor:
        return getattr(self._moe, self._down_attr)

    @property
    def _W_up(self) -> torch.Tensor:
        return getattr(self._moe, self._up_attr)

    @property
    def _gain(self) -> torch.Tensor | None:
        return getattr(self._moe, self._gain_attr) if self._gain_attr is not None else None

    @property
    def _offset(self) -> torch.Tensor | None:
        return getattr(self._moe, self._offset_attr) if self._offset_attr is not None else None

    def __getitem__(self, idx: int) -> _SurrogateView:
        gain = self._gain[idx] if self._gain is not None else None
        offset = self._offset[idx] if self._offset is not None else None
        return _SurrogateView(self._W_down[idx], self._W_up[idx], gain, offset)

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def __iter__(self):
        for i in range(self._n):
            yield self[i]

    def parameters(self):
        """Yield all buffer elements as parameter-like tensors (for device queries)."""
        yield self._W_down
        yield self._W_up
        if self._gain is not None:
            yield self._gain
            yield self._offset


from mesh.model.recompute_guard import is_recompute as _mesh_is_recompute


class MoELayer(nn.Module):
    """Mixture-of-Experts layer with pre-norm and residual.

    Args:
        d_model: Model dimension.
        n_routed_experts: Number of routed experts.
        num_experts_per_tok: Top-k for routing.
        moe_intermediate_size: Expert hidden dimension.
        n_shared_experts: Number of shared (always-on) experts.
        shared_expert_intermediate_size: Hidden dim for shared experts (defaults to moe_intermediate_size).
        routed_scaling_factor: Gate value scaling.
        latent_dim: If set, use LatentMoE with this projection dimension.
        norm_eps: RMSNorm epsilon.
    """

    _SURROGATE_SEMANTIC_STATE_FORMAT = "mesh.moe.surrogate_semantic_state"
    _SURROGATE_SEMANTIC_STATE_VERSION = 2

    def __init__(
        self,
        d_model: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        n_shared_experts: int = 1,
        shared_expert_intermediate_size: int | None = None,
        routed_scaling_factor: float = 1.0,
        latent_dim: int | None = None,
        shared_latent_dim: int | None = None,
        shared_expert_use_routed_latent: bool = False,
        shared_expert_output_scale: float = 1.0,
        shared_expert_zero_init_output: bool = False,
        expert_family_core_intermediate_size: int = 0,
        expert_family_core_lanes: int = 0,
        expert_family_core_gamma: float = 0.0,
        router_type: str = "linear",
        router_routing_dim: int | None = None,
        router_prototypes_per_expert: int = 1,
        router_prototype_temperature: float = 1.0,
        router_input_source: str = "latent",
        router_normalize_input: bool = False,
        router_selection_mode: str = "global_topk",
        router_semantic_lanes: int = 0,
        router_semantic_aligned_rows: int = 0,
        router_semantic_free_rows: int = 0,
        router_load_balancing: str = "adaptive_bias",
        router_quantile_ema: float = 0.9,
        router_fp32: bool = False,
        router_z_loss_coef: float = 0.0,
        router_min_owned_selections: int = 0,
        latent_shared_mixer: str = "none",
        latent_shared_mixer_gate_init: float = -4.0,
        latent_shared_gdn2_head_dim: int = 64,
        latent_shared_gdn2_chunk_size: int = 64,
        norm_eps: float = 1e-6,
        expert_int8: bool = False,
        expert_clip_val: float = 8.0,
        expert_ternary: bool = False,
        expert_activation: str = "relu2",
        owned_experts: set[int] | None = None,
        moe_idx: int = 0,
        lazy_expert_init: bool = False,
        router_hash_spec: HashRouterSpec | None = None,
        gdn2_beta_max: float | None = None,
        gdn2_min_decay: float | None = None,
        gdn2_onorm_eps: float = 1e-6,
        gdn2_onorm_rms_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.moe_idx = int(moe_idx)
        # Hash selection: the router resolves token ids from the explicit
        # ``token_ids`` argument, else the per-forward context MeshModel sets,
        # else (activation-checkpoint replay only) the ids of the last forward.
        self._hash_routed = router_selection_mode == "hash"
        self._hash_last_token_ids: torch.Tensor | None = None
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.latent_dim = latent_dim
        self.shared_latent_dim = shared_latent_dim
        self.shared_expert_use_routed_latent = bool(
            shared_expert_use_routed_latent
        )
        self.shared_expert_output_scale = float(shared_expert_output_scale)
        self.shared_expert_zero_init_output = bool(shared_expert_zero_init_output)
        if self.shared_expert_output_scale < 0.0:
            raise ValueError("shared_expert_output_scale must be nonnegative")
        self.expert_family_core_intermediate_size = int(
            expert_family_core_intermediate_size
        )
        self.expert_family_core_lanes = int(expert_family_core_lanes)
        self.expert_family_core_gamma = float(expert_family_core_gamma)
        if self.expert_family_core_intermediate_size <= 0:
            if self.expert_family_core_lanes != 0 or self.expert_family_core_gamma != 0.0:
                raise ValueError(
                    "family core lanes/gamma require a positive family core intermediate size"
                )
            self.n_expert_families = 0
        else:
            if self.expert_family_core_lanes <= 0:
                raise ValueError("expert_family_core_lanes must be positive")
            if n_routed_experts % self.expert_family_core_lanes != 0:
                raise ValueError(
                    "expert_family_core_lanes must divide n_routed_experts "
                    f"({self.expert_family_core_lanes} !| {n_routed_experts})"
                )
            if not 0.0 < self.expert_family_core_gamma < 1.0:
                raise ValueError("expert_family_core_gamma must be in (0, 1)")
            self.n_expert_families = (
                n_routed_experts // self.expert_family_core_lanes
            )
        self._expert_family_core_scale = math.sqrt(self.expert_family_core_gamma)
        self._expert_private_residual_scale = math.sqrt(
            1.0 - self.expert_family_core_gamma
        )
        if self.shared_expert_use_routed_latent:
            if latent_dim is None:
                raise ValueError(
                    "shared_expert_use_routed_latent requires latent_dim"
                )
            if shared_latent_dim is not None:
                raise ValueError(
                    "shared_expert_use_routed_latent and shared_latent_dim are mutually exclusive"
                )
        self.latent_shared_mixer_type = latent_shared_mixer
        if router_input_source not in {"latent", "prelatent"}:
            raise ValueError(f"unsupported router_input_source={router_input_source!r}")
        self.router_input_source = router_input_source
        self.router_min_owned_selections = int(router_min_owned_selections)
        if self.router_min_owned_selections not in {0, 1}:
            raise ValueError("router_min_owned_selections must be 0 or 1")
        if (
            self.router_min_owned_selections
            and router_selection_mode != "global_topk"
        ):
            raise ValueError(
                "router_min_owned_selections requires global_topk selection"
            )

        # Import here to avoid circular dependency at module level.
        from mesh.model.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)

        # Router input dim depends on whether we use latent projections.
        router_dim = (
            d_model
            if router_input_source == "prelatent"
            else (latent_dim if latent_dim is not None else d_model)
        )
        self.router = SigmoidRouter(
            d_model=router_dim,
            n_experts=n_routed_experts,
            top_k=num_experts_per_tok,
            scaling_factor=routed_scaling_factor,
            router_type=router_type,
            routing_dim=router_routing_dim,
            prototypes_per_expert=router_prototypes_per_expert,
            prototype_temperature=router_prototype_temperature,
            normalize_input=router_normalize_input,
            norm_eps=norm_eps,
            selection_mode=router_selection_mode,
            semantic_lanes=router_semantic_lanes,
            semantic_aligned_rows=router_semantic_aligned_rows,
            semantic_free_rows=router_semantic_free_rows,
            load_balancing=router_load_balancing,
            quantile_ema=router_quantile_ema,
            fp32_logits=router_fp32,
            z_loss_coef=router_z_loss_coef,
            hash_spec=router_hash_spec,
            hash_layer_index=self.moe_idx,
        )

        # Expert class selection (ternary > int8 > float) × (relu2 | swiglu).
        use_swiglu = expert_activation == "swiglu"
        if expert_ternary:
            if use_swiglu:
                from mesh.model.ternary_expert import TernarySwiGLUExpertMLP

                expert_cls = TernarySwiGLUExpertMLP
            else:
                from mesh.model.ternary_expert import TernaryExpertMLP

                expert_cls = TernaryExpertMLP
        elif expert_int8:
            from mesh.model.int8_expert import Int8ExpertMLP

            def expert_cls(d_in, d_hid):
                return Int8ExpertMLP(d_in, d_hid, clip_val=expert_clip_val)
        else:
            if use_swiglu:
                from mesh.model.expert import SwiGLUExpertMLP

                expert_cls = SwiGLUExpertMLP
            else:
                expert_cls = ExpertMLP

        # Experts operate in latent space when latent_dim is set.
        expert_input_dim = latent_dim if latent_dim is not None else d_model

        # Build every authoritative expert from the same seed whether this is
        # a full DDP model or a sparse composer shard. Forking also prevents
        # the number of resident experts from changing initialization of the
        # latent projections and all later shared layers.
        expert_seed_base = int(torch.initial_seed())
        if lazy_expert_init:
            # Deferred construction: keep the recipe so each expert can be
            # rebuilt bit-identically at install time. The seed below is a pure
            # function of (moe_idx, i) and construction runs inside fork_rng,
            # which is what makes deferral safe -- the same invariant this loop
            # already relies on so a sparse composer shard matches full DDP.
            #
            # nn.Linear also resolves its dtype from torch.get_default_dtype()
            # at construction time, and a caller may build the model inside a
            # set_default_dtype() window that is restored before install runs.
            # Capture it, or a deferred expert silently initialises in a
            # different dtype than an eager one would have.
            self._expert_recipe = (
                expert_cls,
                expert_input_dim,
                moe_intermediate_size,
            )
            self._expert_seed_base = expert_seed_base
            self._lazy_moe_idx = int(moe_idx)
            self._expert_init_dtype = torch.get_default_dtype()
            self._lazy_pending = {
                i
                for i in range(n_routed_experts)
                if owned_experts is None or i in owned_experts
            }
        experts = []
        for i in range(n_routed_experts):
            if owned_experts is not None and i not in owned_experts:
                experts.append(None)
                continue
            if lazy_expert_init:
                experts.append(None)
                continue
            expert_seed = expert_seed_base + moe_idx * n_routed_experts + i
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(expert_seed)
                experts.append(expert_cls(expert_input_dim, moe_intermediate_size))
        self.experts = nn.ModuleList(experts)

        # Latent projections (layer-scoped backbone params, not per-expert).
        if latent_dim is not None:
            self.latent_down = nn.Linear(d_model, latent_dim, bias=False)
            self.latent_up = nn.Linear(latent_dim, d_model, bias=False)

        self.latent_shared_mixer: Optional[nn.Module]
        if latent_dim is not None and latent_shared_mixer == "gdn2":
            if latent_dim % latent_shared_gdn2_head_dim != 0:
                raise ValueError(
                    "latent_shared_gdn2_head_dim must divide latent_dim "
                    f"({latent_shared_gdn2_head_dim} !| {latent_dim})"
                )
            from mesh.model.gdn2 import GatedDeltaNet2Layer

            self.latent_shared_mixer = GatedDeltaNet2Layer(
                d_model=latent_dim,
                n_heads=latent_dim // latent_shared_gdn2_head_dim,
                head_dim=latent_shared_gdn2_head_dim,
                chunk_size=latent_shared_gdn2_chunk_size,
                beta_max=gdn2_beta_max,
                min_decay=gdn2_min_decay,
                onorm_eps=gdn2_onorm_eps,
                onorm_rms_floor=gdn2_onorm_rms_floor,
            )
            self.latent_shared_gate = nn.Parameter(
                torch.tensor(float(latent_shared_mixer_gate_init), dtype=torch.float32)
            )
        elif latent_shared_mixer in ("", "none", None):
            self.latent_shared_mixer = None
            self.register_parameter("latent_shared_gate", None)
        else:
            raise ValueError(f"Unsupported latent_shared_mixer={latent_shared_mixer!r}")

        # Shared experts: optionally operate in shared_latent_dim space.
        shared_intermediate = shared_expert_intermediate_size or moe_intermediate_size
        if expert_ternary:
            shared_cls = ExpertMLP
        elif expert_int8:

            def shared_cls(d_in, d_hid):
                return Int8ExpertMLP(d_in, d_hid, clip_val=expert_clip_val)
        else:
            shared_cls = expert_cls

        shared_input_dim = (
            latent_dim
            if self.shared_expert_use_routed_latent
            else (shared_latent_dim if shared_latent_dim is not None else d_model)
        )
        # Do not perturb initialization of the established model when this
        # optional branch is enabled. The fork gives every shared expert a
        # deterministic initialization while restoring the caller RNG state.
        with torch.random.fork_rng(devices=[]):
            self.shared_experts = nn.ModuleList(
                [
                    shared_cls(shared_input_dim, shared_intermediate)
                    for _ in range(n_shared_experts)
                ]
            )
        if self.shared_expert_zero_init_output:
            for shared_expert in self.shared_experts:
                down_proj = getattr(shared_expert, "down_proj", None)
                weight = getattr(down_proj, "weight", None)
                if weight is None:
                    raise ValueError(
                        "zero-initialized shared experts require down_proj.weight"
                    )
                nn.init.zeros_(weight)

        # Track C exact family cores are replicated model state. Routed expert
        # e belongs to owner lane e % G and family e // G, so each family has
        # exactly one private residual expert from every logical owner lane.
        if use_swiglu:
            from mesh.model.expert import SwiGLUExpertMLP

            family_core_cls = SwiGLUExpertMLP
        else:
            family_core_cls = ExpertMLP
        self._expert_family_core_use_swiglu = use_swiglu
        family_cores = []
        for family_idx in range(self.n_expert_families):
            core_seed = (
                expert_seed_base
                + 0x5F3759DF
                + moe_idx * max(1, self.n_expert_families)
                + family_idx
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(core_seed)
                family_cores.append(
                    family_core_cls(
                        expert_input_dim,
                        self.expert_family_core_intermediate_size,
                    )
                )
        self.expert_family_cores = nn.ModuleList(family_cores)

        # Shared latent projections (separate from routed latent projections).
        # Only create if there are shared experts to project for.
        if (
            shared_latent_dim is not None
            and not self.shared_expert_use_routed_latent
            and n_shared_experts > 0
        ):
            self.shared_latent_down = nn.Linear(d_model, shared_latent_dim, bias=False)
            self.shared_latent_up = nn.Linear(shared_latent_dim, d_model, bias=False)

        self._last_shared_expert_stats: dict[str, torch.Tensor] = {}
        self._last_expert_family_core_stats: dict[str, torch.Tensor] = {}

        # Multi-composer surrogate fields (None = single composer, no-op)
        self._surrogates: Optional[nn.ModuleList] = None  # Routed expert surrogates
        self._shared_surrogates: Optional[nn.ModuleList] = None  # Shared expert surrogates
        self._owned_experts: Optional[set] = None  # Routed expert ownership
        self._owned_shared: Optional[set] = None  # Shared expert ownership
        self._detach_routed: bool = True
        self._detach_shared: bool = False
        self._owned_input_grad_scale: float = 1.0
        self._router_score_cv_rho: float | None = None
        self._expert_input_vjp_mode: str = "detached"
        self._expert_input_vjp_rho: float = 0.0
        self._inverse_owner_scale: float = 1.0
        self._surrogate_affine: bool = False
        self._surrogate_transactional_publication: bool = False
        self._last_evolved_surrogate_stats: dict[str, torch.Tensor] = {}
        self._surrogate_event_trigger: bool = False
        self._surrogate_event_min_samples: int = 32
        self._surrogate_event_z: float = 1.96
        self._surrogate_event_min_lcb: float = 0.0
        self._surrogate_event_network_price: float = 0.0
        self._surrogate_event_min_raw_health: float = 0.0
        self._surrogate_event_max_age: int = 100
        self._surrogate_event_max_age_min_finite_samples: int = 0
        self._surrogate_event_max_age_error_ceiling: float = 0.0
        self._surrogate_event_max_age_relative_regression: float = 0.0
        self._surrogate_event_cooldown_steps: int = 5
        self._surrogate_event_byte_cap: int = 1 << 20
        self._surrogate_event_cold_quota: int = 1
        self._surrogate_event_svd_rank: int = 8
        self._surrogate_event_fdr: float = 0.05
        self._surrogate_publication_wave_index: int = 0
        self._surrogate_post_apply_audits: dict[int, dict[str, float]] = {}
        # Retrospective publication quality must compare two functions on the
        # same future target/window. Keep the displaced function on CPU until
        # that comparison is consumed; the admission-time scalar alone is not
        # comparable after the authoritative expert has moved.
        self._surrogate_post_apply_reference_factors: dict[
            int, dict[str, torch.Tensor]
        ] = {}
        self._surrogate_governor_counters: dict[str, float] = {
            "audited": 0.0,
            "false_publications": 0.0,
            "wasted_bytes": 0.0,
            "accepted_bytes": 0.0,
            "byte_cap_rejections": 0.0,
            "cooldown_rejections": 0.0,
            "hysteresis_rejections": 0.0,
            "cold_quota_rejections": 0.0,
        }
        self._last_surrogate_publication_stats: dict[int, object] = {}
        self._last_surrogate_publication_wave_stats: dict[str, float] = {}
        self._last_surrogate_health_stats: dict[int, dict[str, float]] = {}
        self._last_surrogate_health_record_stats: dict[str, float] = {}
        self._last_surrogate_transaction_manifests: dict[int, dict[str, object]] = {}
        self._pending_surrogate_transaction_manifests: dict[
            int, dict[str, object]
        ] = {}
        self._pending_surrogate_transaction_payloads: dict[
            int, dict[str, torch.Tensor]
        ] = {}
        self._pending_surrogate_publications: list[tuple] = []
        self._surrogate_latent_version: int = 0
        self._surrogate_evidence_invalidation_generation: int = 0
        self._surrogate_publication_provenance: dict[int, dict[str, object]] = {}
        self._surrogate_compression_ef: dict[int, dict[str, torch.Tensor]] = {}
        self._pending_surrogate_compression_ef: dict[int, dict[str, object]] = {}
        self._surrogate_semantic_lock = threading.RLock()
        self._anchor_exact: bool = False  # Force real forward this step
        self._capture_router_mass_penalty: bool = False
        self._last_router_indices: Optional[torch.Tensor] = None
        self._last_router_weights: Optional[torch.Tensor] = None
        self._expert_gradient_bridge = None
        self._expert_shadow_backflow = None

        # Track H mixed execution.  Ownership remains authoritative for refit
        # and publication, while this independent mask selects the additional
        # remote experts executed through the packed LTE path on this composer.
        self._mixed_exact_experts: Optional[set[int]] = None
        self._mixed_exact_attach_input_vjp: bool = True
        self.register_buffer("_mixed_exact_lut", None, persistent=False)

        # Track D production-shaped simulator. Every composer evaluates one
        # authoritative hidden fragment of every selected expert and completes
        # the forward with detached, published surrogates for the other
        # fragments. The full modules may remain resident in an algorithmic
        # control, but the live graph touches only the local hidden slice.
        self._expert_fragment_count: int = 0
        self._expert_fragment_id: int = 0
        self._expert_fragment_partition: str = "interleaved"
        self._expert_fragment_surrogate_rank: int = 0
        self._expert_fragment_forward_blend: float = 1.0
        self._expert_fragment_refit_active: bool = False
        self.register_buffer("_expert_fragment_channels", None, persistent=False)
        self.register_buffer("_fragment_surr_down_bank", None, persistent=False)
        self.register_buffer("_fragment_surr_up_bank", None, persistent=False)
        self._fragment_remote_down_cache: Optional[torch.Tensor] = None
        self._fragment_remote_up_cache: Optional[torch.Tensor] = None

        # Rolling calibration ring buffer (CPU-side).
        # Populated from training forward passes — no dedicated calibration forward needed.
        # Each entry is one micro-batch of (expert_input, indices).
        self._cal_ring_x: deque[torch.Tensor] = deque()  # CPU bf16 tensors
        self._cal_ring_indices: deque[torch.Tensor] = deque()  # CPU int16 tensors
        self._cal_ring_latent_versions: deque[int] = deque()
        self._cal_ring_records: deque[dict[str, object]] = deque()
        self._cal_record_sequence: int = 0
        self._cal_ring_max: int = 16  # max entries (configurable)
        self._cal_ring_lock = threading.Lock()  # guards ring buffer access
        self._cal_capture_enabled: bool = False  # set True when evidence is needed
        audit_ordinals = os.environ.get("MESH_AUDIT_SNAPSHOT_MOE_ORDINALS", "")
        audit_ordinal_set = {
            int(value.strip())
            for value in audit_ordinals.split(",")
            if value.strip()
        }
        self._audit_capture_evidence = (
            bool(audit_ordinal_set) and self.moe_idx in audit_ordinal_set
        )
        if self._audit_capture_evidence:
            self._cal_capture_enabled = True
        self._audit_capture_router_state = (
            os.environ.get("MESH_AUDIT_CAPTURE_ROUTER_STATE", "0") == "1"
            and self._audit_capture_evidence
        )
        self._audit_capture_tokens = max(
            1, int(os.environ.get("MESH_AUDIT_CAPTURE_TOKENS", "1024"))
        )

        # Legacy single-snapshot cache (still used for shared expert x_flat when n_shared > 0)
        self._cal_cache_x_flat: Optional[torch.Tensor] = None  # Cached d_model x_flat for shared

        # Ternary weight cache: avoids re-quantizing frozen expert weights every
        # microbatch (32 microbatches × 32 experts × 2 matrices = 2048 quantizations/step).
        # Controlled by _enable_ternary_cache flag (set by trainer from config).
        # Stored as .T (transposed) since bmm needs (d, hidden) / (hidden, d).
        # NOTE: These per-expert dicts are ONLY used as a source cache for
        # _ensure_owned_weight_cache(); the stacked tensors are what the forward
        # path actually indexes into. Do NOT duplicate storage — the stacked
        # cache references or copies from here.
        self._ternary_cache_up: dict[
            int, torch.Tensor
        ] = {}  # expert_idx → quantized up_proj.weight.T
        self._ternary_cache_down: dict[
            int, torch.Tensor
        ] = {}  # expert_idx → quantized down_proj.weight.T
        self._enable_ternary_cache: bool = False  # Set by trainer from config

        # Stacked owned-expert weight cache for all-at-once bmm in surrogate path.
        # Built lazily by _ensure_owned_weight_cache(), invalidated on weight update.
        # OWNED-ONLY: allocates (n_owned, d, hidden) not (n_routed, d, hidden).
        # _global_to_local maps global expert ID → local index in the stacked tensor.
        self._owned_W_up_stacked: Optional[torch.Tensor] = None
        self._owned_W_down_stacked: Optional[torch.Tensor] = None
        self._global_to_local: Optional[torch.Tensor] = (
            None  # (n_routed_experts,) → local idx or -1
        )
        self._force_owned_cache_rebuild: bool = False  # Set True for CPU experts + STE training

        # Stacked packed expert data for lazy-dequant BMM (uint8, ~56MB vs 468MB bf16).
        # Built once by _build_packed_stacks(), invalidated on weight update.
        self._packed_up_stack: Optional[torch.Tensor] = None  # (n_owned, packed_cols) uint8
        self._packed_down_stack: Optional[torch.Tensor] = None
        self._alpha_up_stack: Optional[torch.Tensor] = None  # (n_owned,) float32
        self._alpha_down_stack: Optional[torch.Tensor] = None
        self._packed_out_features_up: int = 0
        self._packed_in_features_up: int = 0
        self._packed_out_features_down: int = 0
        self._packed_in_features_down: int = 0
        self._use_lazy_dequant: bool = False  # Set True when packed stacks are available

        # Batch STE: non-blocking D2H gradient pipeline (lazy-init on first use).
        # Staging buffers (CPU pinned) hold one micro-batch's stacked gradient.
        # D2H stream copies grad from GPU → staging asynchronously.
        # ExpertGradientPipeline calls commit_staging() between micro-batches.
        self._d2h_staging_up: Optional[torch.Tensor] = None  # [n_owned, d_in, hidden]
        self._d2h_staging_down: Optional[torch.Tensor] = None  # [n_owned, hidden, d_in]
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self._d2h_event: Optional[torch.cuda.Event] = None
        self._batch_ste_dummy: Optional[torch.Tensor] = None  # autograd handle (NOT nn.Parameter)
        self._d2h_staging_dirty: list = [False]  # mutable flag holder for backward
        self._owned_expert_ids: Optional[list[int]] = None  # for staging scatter

        # Compilable core function for owned-expert bmm dispatch.
        # Defaults to the module-level function; trainer can swap in a compiled version.
        self._owned_bmm_core = _owned_expert_bmm_core

        # Grouped BMM auto-detection: set capability flag when we can use
        # chunked torch.bmm instead of per-expert loop (A100/L40S/4090 path).
        # Runtime check for is_cuda/dtype happens at forward time.
        self._grouped_bmm_capable = self._check_grouped_bmm_capable()

        # Profiling: CUDA event timing around router, expert dispatch, shared experts.
        # Set by trainer from config.profile_experts.
        self._profile_experts: bool = False
        self._profile_timings: dict[str, float] = {}  # Populated per forward pass

        # DeepGEMM component timing: accumulates ms across micro-batches,
        # logged and reset by collect_deepgemm_timings().
        self._dg_timings: dict[str, float] = {}
        self._dg_timing_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def _check_grouped_bmm_capable(self) -> bool:
        """Check if grouped BMM path is usable for this MoE layer.

        Requires:
        - No DeepGEMM (SM90+ has faster FP8 grouped GEMM)
        - More than 1 expert
        - No SwiGLU experts (3-matrix, not supported)
        - ExpertMLP or TernaryExpertMLP with plain up_proj.weight/down_proj.weight
        - Not Int8ExpertMLP, PackedTernaryExpertMLP, or LoRA-wrapped
        """
        if not HAS_GROUPED_BMM:
            return False
        if HAS_DEEPGEMM:
            return False
        if self.n_routed_experts <= 1:
            return False
        if len(self.experts) == 0:
            return False

        # Find first non-None expert (experts may be sparse after lazy build)
        e0 = None
        for expert in self.experts:
            if expert is not None:
                e0 = expert
                break
        if e0 is None:
            return False

        # Exclude SwiGLU (has gate_proj)
        if hasattr(e0, "gate_proj"):
            return False

        # Exclude unsupported expert types
        from mesh.model.int8_expert import Int8ExpertMLP
        from mesh.model.packed_ternary import PackedTernaryExpertMLP
        from mesh.model.trainable_packed_ternary import TrainablePackedTernaryExpertMLP

        if isinstance(e0, (Int8ExpertMLP, PackedTernaryExpertMLP, TrainablePackedTernaryExpertMLP)):
            return False

        # Must have plain up_proj.weight and down_proj.weight (not LoRA-wrapped)
        if not hasattr(e0, "up_proj") or not hasattr(e0.up_proj, "weight"):
            return False
        if not hasattr(e0, "down_proj") or not hasattr(e0.down_proj, "weight"):
            return False
        if not isinstance(e0.up_proj.weight, (torch.Tensor, nn.Parameter)):
            return False
        if not isinstance(e0.down_proj.weight, (torch.Tensor, nn.Parameter)):
            return False

        return True

    def install_expert_gradient_bridge(self, runtime) -> None:
        """Attach an optional observation/optimization bridge to this layer."""
        self._expert_gradient_bridge = runtime

    def install_expert_shadow_backflow(self, runtime) -> None:
        """Attach a shadow estimator that never participates in the live forward."""
        self._expert_shadow_backflow = runtime

    def install_mixed_exact_surrogate_execution(
        self,
        *,
        exact_experts: set[int],
        attach_input_vjp: bool = True,
    ) -> None:
        """Execute a deterministic expert cohort exactly and surrogate the tail.

        ``_owned_experts`` continues to define authoritative ownership.  The
        supplied set is an execution role mask and must include every locally
        owned expert.  Exact remote assignments use the packed federated-LTE
        runtime; all remaining assignments use the published surrogate bank.
        """

        if self._surrogates is None:
            raise RuntimeError("mixed exact execution requires installed surrogates")
        normalized = {int(expert_id) for expert_id in exact_experts}
        if not normalized:
            raise ValueError("mixed exact execution requires a non-empty cohort")
        if min(normalized) < 0 or max(normalized) >= self.n_routed_experts:
            raise ValueError("mixed exact cohort contains an invalid expert id")
        owned = set(self._owned_experts or ())
        if not owned.issubset(normalized):
            missing = sorted(owned - normalized)
            raise ValueError(
                "mixed exact cohort must contain every owned expert; "
                f"missing={missing[:8]}"
            )
        if len(normalized) >= self.n_routed_experts:
            raise ValueError("mixed exact cohort must leave a surrogate tail")
        self._mixed_exact_experts = normalized
        self._mixed_exact_attach_input_vjp = bool(attach_input_vjp)
        self._mixed_exact_lut = None

    def _build_mixed_exact_lut(self, device: torch.device) -> None:
        if self._mixed_exact_experts is None:
            self._mixed_exact_lut = None
            return
        lut = torch.zeros(self.n_routed_experts, dtype=torch.bool, device=device)
        lut[
            torch.tensor(
                sorted(self._mixed_exact_experts),
                dtype=torch.long,
                device=device,
            )
        ] = True
        self._mixed_exact_lut = lut

    def install_surrogates(
        self,
        owned_experts: set,
        owned_shared: Optional[set],
        surrogate_rank: int,
        shared_surrogate_rank: int,
        detach_routed: bool = True,
        detach_shared: bool = False,
        owned_input_grad_scale: float = 1.0,
        surrogate_affine: bool = False,
        router_score_cv_rho: float | None = None,
        expert_input_vjp_mode: str = "detached",
        expert_input_vjp_rho: float = 0.0,
        inverse_owner_scale: float | None = None,
        surrogate_event_trigger: bool = False,
        surrogate_event_min_samples: int = 32,
        surrogate_event_z: float = 1.96,
        surrogate_event_min_lcb: float = 0.0,
        surrogate_event_network_price: float = 0.0,
        surrogate_event_min_raw_health: float = 0.0,
        surrogate_event_max_age: int = 100,
        surrogate_event_max_age_min_finite_samples: int = 0,
        surrogate_event_max_age_error_ceiling: float = 0.0,
        surrogate_event_max_age_relative_regression: float = 0.0,
        surrogate_event_cooldown_steps: int = 5,
        surrogate_event_byte_cap: int = 1 << 20,
        surrogate_event_cold_quota: int = 1,
        surrogate_event_svd_rank: int = 8,
        surrogate_event_fdr: float = 0.05,
        transactional_publication: bool = False,
    ):
        """Install surrogates for non-owned experts. Called once during setup.

        Uses stacked buffers instead of nn.ModuleList[SurrogateExpert] to avoid
        ~3.6GB of duplicate nn.Parameter storage. The forward path indexes directly
        into these buffers; the SurrogateWeightStore provides a compatibility layer
        for code that accesses individual surrogates by index.

        Args:
            owned_experts: Set of routed expert indices this composer owns.
            owned_shared: Set of shared expert indices this composer owns (None = owns all).
            surrogate_rank: LoRA rank for routed expert surrogates.
            shared_surrogate_rank: LoRA rank for shared expert surrogates.
            detach_routed: Stop gradient through routed surrogates.
            detach_shared: Stop gradient through shared surrogates.
            owned_input_grad_scale: Scale only dL/d(expert_input) through owned experts.
        """
        d = self.norm.weight.shape[0]
        self._owned_experts = owned_experts
        self._owned_shared = owned_shared
        self._detach_routed = detach_routed
        self._detach_shared = detach_shared
        self._owned_input_grad_scale = float(owned_input_grad_scale)
        from mesh.model.parallax_evolution import INPUT_VJP_MODES

        if expert_input_vjp_mode not in INPUT_VJP_MODES:
            raise ValueError(
                f"unsupported expert_input_vjp_mode={expert_input_vjp_mode!r}"
            )
        inferred_scale = (
            float(self.n_routed_experts) / float(max(1, len(owned_experts)))
            if owned_experts
            else 1.0
        )
        self._inverse_owner_scale = float(inverse_owner_scale or inferred_scale)
        self._router_score_cv_rho = (
            None if router_score_cv_rho is None else float(router_score_cv_rho)
        )
        self._expert_input_vjp_mode = expert_input_vjp_mode
        self._expert_input_vjp_rho = float(expert_input_vjp_rho)
        self._surrogate_affine = bool(surrogate_affine)
        self._surrogate_transactional_publication = bool(
            transactional_publication
            or surrogate_affine
            or router_score_cv_rho is not None
            or expert_input_vjp_mode != "detached"
            or surrogate_event_trigger
        )
        self._surrogate_event_trigger = bool(surrogate_event_trigger)
        self._surrogate_event_min_samples = int(surrogate_event_min_samples)
        self._surrogate_event_z = float(surrogate_event_z)
        self._surrogate_event_min_lcb = float(surrogate_event_min_lcb)
        self._surrogate_event_network_price = float(surrogate_event_network_price)
        self._surrogate_event_min_raw_health = float(
            surrogate_event_min_raw_health
        )
        self._surrogate_event_max_age = int(surrogate_event_max_age)
        self._surrogate_event_max_age_min_finite_samples = int(
            surrogate_event_max_age_min_finite_samples
        )
        self._surrogate_event_max_age_error_ceiling = float(
            surrogate_event_max_age_error_ceiling
        )
        self._surrogate_event_max_age_relative_regression = float(
            surrogate_event_max_age_relative_regression
        )
        self._surrogate_event_cooldown_steps = int(
            surrogate_event_cooldown_steps
        )
        self._surrogate_event_byte_cap = int(surrogate_event_byte_cap)
        self._surrogate_event_cold_quota = int(surrogate_event_cold_quota)
        self._surrogate_event_svd_rank = int(surrogate_event_svd_rank)
        if self._surrogate_event_cooldown_steps < 0:
            raise ValueError("surrogate_event_cooldown_steps must be nonnegative")
        if (
            not math.isfinite(self._surrogate_event_max_age_error_ceiling)
            or self._surrogate_event_max_age_error_ceiling < 0.0
        ):
            raise ValueError(
                "surrogate_event_max_age_error_ceiling must be finite and nonnegative"
            )
        if self._surrogate_event_max_age_min_finite_samples < 0:
            raise ValueError(
                "surrogate_event_max_age_min_finite_samples must be nonnegative"
            )
        if (
            self._surrogate_event_max_age_min_finite_samples
            > self._surrogate_event_min_samples
        ):
            raise ValueError(
                "surrogate_event_max_age_min_finite_samples must not exceed "
                "surrogate_event_min_samples"
            )
        if (
            not math.isfinite(self._surrogate_event_max_age_relative_regression)
            or self._surrogate_event_max_age_relative_regression < 0.0
        ):
            raise ValueError(
                "surrogate_event_max_age_relative_regression must be finite and "
                "nonnegative"
            )
        if self._surrogate_event_byte_cap <= 0:
            raise ValueError("surrogate_event_byte_cap must be positive")
        if self._surrogate_event_cold_quota < 0:
            raise ValueError("surrogate_event_cold_quota must be nonnegative")
        if self._surrogate_event_svd_rank <= 0:
            raise ValueError("surrogate_event_svd_rank must be positive")
        if not 0.0 < float(surrogate_event_fdr) <= 1.0:
            raise ValueError("surrogate_event_fdr must be in (0, 1]")
        self._surrogate_event_fdr = float(surrogate_event_fdr)

        # Routed surrogates: stacked buffers (n_routed, d, rank) and (n_routed, rank, d)
        # Use the same dtype as model weights for autocast compatibility: the
        # construction default (bf16 under the trainer's window), NOT the
        # pre-norm gain, which is fp32 under MESH_NORM_GAIN_FP32.
        _dtype = torch.get_default_dtype()
        expert_dim = self.latent_dim if self.latent_dim is not None else d
        self.register_buffer(
            "_surr_W_down_buf",
            torch.zeros(self.n_routed_experts, expert_dim, surrogate_rank, dtype=_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_surr_W_up_buf",
            torch.zeros(self.n_routed_experts, surrogate_rank, expert_dim, dtype=_dtype),
            persistent=False,
        )
        if self._surrogate_affine:
            self.register_buffer(
                "_surr_gain_buf",
                torch.ones(self.n_routed_experts, expert_dim, dtype=_dtype),
                persistent=False,
            )
            self.register_buffer(
                "_surr_offset_buf",
                torch.zeros(self.n_routed_experts, expert_dim, dtype=_dtype),
                persistent=False,
            )
        else:
            self.register_buffer("_surr_gain_buf", None, persistent=False)
            self.register_buffer("_surr_offset_buf", None, persistent=False)
        self.register_buffer(
            "_surr_version_buf",
            torch.zeros(self.n_routed_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_surr_age_buf",
            torch.zeros(self.n_routed_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_surr_trigger_armed_buf",
            torch.ones(self.n_routed_experts, dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "_surr_last_exchange_version_buf",
            torch.full((self.n_routed_experts,), -1, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_surr_latent_version_buf",
            torch.full(
                (self.n_routed_experts,),
                int(self._surrogate_latent_version),
                dtype=torch.int64,
            ),
            persistent=False,
        )
        # Transactional publications require every composer to begin from the
        # same base checksum. Expert ownership changes RNG consumption across
        # composers, so transactional surrogate initialization must not depend
        # on the ambient per-rank generator.
        surrogate_generator = None
        if self._surrogate_transactional_publication:
            surrogate_generator = torch.Generator(
                device=self._surr_W_down_buf.device
            )
            surrogate_seed = (
                0x535552524F474154
                ^ ((int(self.moe_idx) + 1) * 0x1F123BB5)
                ^ (int(self.n_routed_experts) * 0x45D9F3B)
                ^ (int(expert_dim) * 0x119DE1F3)
                ^ (int(surrogate_rank) * 0x3449D)
            ) & 0x7FFFFFFFFFFFFFFF
            surrogate_generator.manual_seed(surrogate_seed)

        # Initialize with small random values (matches SurrogateExpert default init).
        nn.init.kaiming_uniform_(
            self._surr_W_down_buf.view(-1, surrogate_rank),
            generator=surrogate_generator,
        )
        nn.init.kaiming_uniform_(
            self._surr_W_up_buf.view(-1, expert_dim),
            generator=surrogate_generator,
        )
        self._surrogates = SurrogateWeightStore(
            self,
            "_surr_W_down_buf",
            "_surr_W_up_buf",
            self.n_routed_experts,
            "_surr_gain_buf" if self._surrogate_affine else None,
            "_surr_offset_buf" if self._surrogate_affine else None,
        )

        # Shared surrogates: stacked buffers
        shared_dim = (
            self.latent_dim
            if self.shared_expert_use_routed_latent
            else (self.shared_latent_dim if self.shared_latent_dim else d)
        )
        self.register_buffer(
            "_shared_surr_W_down_buf",
            torch.zeros(self.n_shared_experts, shared_dim, shared_surrogate_rank, dtype=_dtype),
            persistent=False,
        )
        self.register_buffer(
            "_shared_surr_W_up_buf",
            torch.zeros(self.n_shared_experts, shared_surrogate_rank, shared_dim, dtype=_dtype),
            persistent=False,
        )
        if self.n_shared_experts > 0:
            nn.init.kaiming_uniform_(
                self._shared_surr_W_down_buf.view(-1, shared_surrogate_rank),
                generator=surrogate_generator,
            )
            nn.init.kaiming_uniform_(
                self._shared_surr_W_up_buf.view(-1, shared_dim),
                generator=surrogate_generator,
            )
        self._shared_surrogates = SurrogateWeightStore(
            self,
            "_shared_surr_W_down_buf",
            "_shared_surr_W_up_buf",
            self.n_shared_experts,
        )

        # Enable rolling calibration capture from training forward passes
        self._cal_capture_enabled = True

        # Grouped dispatch LUT (built lazily, tiny — registered as non-persistent buffer
        # so it follows .to()/.cuda() device moves)
        self.register_buffer("_is_owned_lut", None, persistent=False)

    def install_fragmented_surrogate_execution(
        self,
        *,
        fragments: int,
        fragment_id: int,
        partition_strategy: str = "interleaved",
        forward_blend: float = 1.0,
    ) -> None:
        """Enable local-real plus remote-surrogate hidden fragmentation.

        ``install_surrogates`` must be called first with every expert locally
        addressable. Its rank is the per-fragment surrogate rank; this method
        adds the canonical F-way publication bank and derives a packed remote
        surrogate from it after each exchange.
        """

        if self._surrogates is None or self._surr_W_down_buf is None:
            raise RuntimeError("fragmented execution requires installed surrogates")
        if fragments <= 1 or not 0 <= fragment_id < fragments:
            raise ValueError("fragment_id must address one of at least two fragments")
        if not 0.0 <= float(forward_blend) <= 1.0:
            raise ValueError("fragment forward blend must be in [0, 1]")
        resident = [expert for expert in self.experts if expert is not None]
        if len(resident) != self.n_routed_experts:
            raise ValueError("fragmented execution requires every expert resident")
        first = resident[0]
        if hasattr(first, "gate_proj"):
            raise ValueError("initial fragmented runtime supports two-matrix experts")
        hidden_width = int(first.up_proj.weight.shape[0])
        from mesh.model.expert_fragmentation import build_fragment_partition

        partition = build_fragment_partition(
            hidden_width,
            fragments,
            strategy=partition_strategy,
            seed=0,
        )
        channels = partition[fragment_id].to(self.norm.weight.device)
        rank = int(self._surr_W_down_buf.shape[-1])
        expert_dim = int(self._surr_W_down_buf.shape[1])
        self._expert_fragment_count = int(fragments)
        self._expert_fragment_id = int(fragment_id)
        self._expert_fragment_partition = str(partition_strategy)
        self._expert_fragment_surrogate_rank = rank
        self._expert_fragment_forward_blend = float(forward_blend)
        self._expert_fragment_channels = channels
        self._fragment_surr_down_bank = torch.zeros(
            fragments,
            self.n_routed_experts,
            expert_dim,
            rank,
            dtype=self._surr_W_down_buf.dtype,
            device=self._surr_W_down_buf.device,
        )
        self._fragment_surr_up_bank = torch.zeros(
            fragments,
            self.n_routed_experts,
            rank,
            expert_dim,
            dtype=self._surr_W_up_buf.dtype,
            device=self._surr_W_up_buf.device,
        )
        self._fragment_remote_down_cache = None
        self._fragment_remote_up_cache = None

    @torch.no_grad()
    def install_fragment_surrogate_bank_row(self, fragment_id: int) -> None:
        """Copy this composer's fitted local factors into a bank row."""

        if self._fragment_surr_down_bank is None or self._fragment_surr_up_bank is None:
            raise RuntimeError("fragmented surrogate bank is not installed")
        if not 0 <= int(fragment_id) < self._expert_fragment_count:
            raise ValueError("fragment surrogate bank row is out of range")
        self._fragment_surr_down_bank[int(fragment_id)].copy_(self._surr_W_down_buf)
        self._fragment_surr_up_bank[int(fragment_id)].copy_(self._surr_W_up_buf)

    @torch.no_grad()
    def rebuild_remote_fragment_surrogate_cache(self) -> None:
        """Pack every nonlocal fragment into one additive low-rank surrogate."""

        if self._fragment_surr_down_bank is None or self._fragment_surr_up_bank is None:
            raise RuntimeError("fragmented surrogate bank is not installed")
        remote = [
            fragment
            for fragment in range(self._expert_fragment_count)
            if fragment != self._expert_fragment_id
        ]
        down = self._fragment_surr_down_bank[remote]
        up = self._fragment_surr_up_bank[remote]
        # [F-1,E,d,r] -> [E,d,(F-1)r]
        self._fragment_remote_down_cache = down.permute(1, 2, 0, 3).reshape(
            self.n_routed_experts,
            down.shape[2],
            -1,
        ).contiguous()
        # [F-1,E,r,d] -> [E,(F-1)r,d]
        self._fragment_remote_up_cache = up.permute(1, 0, 2, 3).reshape(
            self.n_routed_experts,
            -1,
            up.shape[-1],
        ).contiguous()

    def _build_owned_lut(self, device: torch.device):
        """Build ownership lookup table for grouped dispatch."""
        if self._owned_experts is None:
            return
        owned_list = sorted(self._owned_experts)
        owned_ids = torch.tensor(owned_list, dtype=torch.long, device=device)
        self._is_owned_lut = torch.zeros(self.n_routed_experts, dtype=torch.bool, device=device)
        self._is_owned_lut[owned_ids] = True

    def _owned_router_mask(self, device: torch.device) -> torch.Tensor | None:
        if self.router_min_owned_selections == 0 or self._owned_experts is None:
            return None
        if self._is_owned_lut is None or self._is_owned_lut.device != device:
            self._build_owned_lut(device)
        return self._is_owned_lut

    def invalidate_surrogate_cache(self):
        """Refresh derived execution views after a surrogate publication.

        These views used to be cleared and rebuilt lazily by the next forward.
        That is unsafe once ``forward_hidden`` is compiled: a graph break can
        resume after another thread (or an activation-boundary callback) has
        cleared the Python attributes, leaving the grouped fallback with a
        ``None`` weight cache.  Keep a valid execution view installed whenever
        the canonical surrogate buffers exist.  The first forward still builds
        lazily during initial module construction.
        """

        down = getattr(self, "_surr_W_down_buf", None)
        up = getattr(self, "_surr_W_up_buf", None)
        if torch.is_tensor(down) and torch.is_tensor(up):
            self._build_surrogate_weight_cache(down.device)
            return
        self._surr_W_down_cache = None
        self._surr_W_up_cache = None
        self._surr_gain_cache = None
        self._surr_offset_cache = None

    @torch.no_grad()
    def advance_surrogate_publication_age(self, steps: int = 1) -> None:
        """Advance event-publication age in optimizer-step units.

        Age is independent of whether an expert happened to receive enough
        calibration samples for a candidate fit on this step. This makes the
        max-age watchdog meaningful for cold experts and for rotating refit
        schedules. Accepted publication is the only normal path that resets it.
        """

        if not self._surrogate_event_trigger or self._surr_age_buf is None:
            return
        increment = max(0, int(steps))
        if increment == 0:
            return
        if self._owned_experts is None:
            self._surr_age_buf.add_(increment)
            return
        owned = torch.tensor(
            sorted(self._owned_experts),
            device=self._surr_age_buf.device,
            dtype=torch.long,
        )
        if owned.numel():
            self._surr_age_buf.index_add_(
                0,
                owned,
                torch.full_like(owned, increment, dtype=self._surr_age_buf.dtype),
            )

    @property
    def surrogate_latent_version(self) -> int:
        """Canonical latent-interface version used by new surrogate evidence."""

        return int(self._surrogate_latent_version)

    def _surrogate_semantic_geometry(self) -> dict[str, object]:
        if self._surrogates is None or self._shared_surrogates is None:
            raise RuntimeError("surrogates must be installed before semantic state is used")
        return {
            "layer_index": int(self.moe_idx),
            "d_model": int(self.d_model),
            "latent_dim": self.latent_dim,
            "shared_latent_dim": self.shared_latent_dim,
            "shared_expert_use_routed_latent": self.shared_expert_use_routed_latent,
            "n_routed_experts": int(self.n_routed_experts),
            "n_shared_experts": int(self.n_shared_experts),
            "surrogate_rank": int(self._surr_W_down_buf.shape[-1]),
            "shared_surrogate_rank": int(self._shared_surr_W_down_buf.shape[-1]),
            "surrogate_affine": bool(self._surrogate_affine),
            "router_scaling_factor": float(self.router.scaling_factor),
            "router_score_cv_rho": self._router_score_cv_rho,
            "expert_input_vjp_mode": self._expert_input_vjp_mode,
            "expert_input_vjp_rho": float(self._expert_input_vjp_rho),
            "inverse_owner_scale": float(self._inverse_owner_scale),
            "event_min_raw_health": float(self._surrogate_event_min_raw_health),
            "event_cooldown_steps": int(self._surrogate_event_cooldown_steps),
            "event_byte_cap": int(self._surrogate_event_byte_cap),
            "event_cold_quota": int(self._surrogate_event_cold_quota),
            "event_svd_rank": int(self._surrogate_event_svd_rank),
            "event_fdr": float(self._surrogate_event_fdr),
        }

    def _surrogate_parameter_layout(self, expert_idx: int) -> dict[str, torch.Tensor]:
        if self._surrogates is None:
            raise RuntimeError("surrogates are not installed")
        if not 0 <= int(expert_idx) < self.n_routed_experts:
            raise ValueError(f"surrogate expert index out of range: {expert_idx}")
        return dict(self._surrogates[int(expert_idx)].named_parameters())

    @staticmethod
    def _clone_surrogate_metadata(value: object, *, path: str) -> object:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite surrogate metadata at {path}")
            return value
        if isinstance(value, Mapping):
            cloned: dict[str, object] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError(f"surrogate metadata key at {path} must be a string")
                cloned[key] = MoELayer._clone_surrogate_metadata(
                    item,
                    path=f"{path}.{key}",
                )
            return cloned
        if isinstance(value, list):
            return [
                MoELayer._clone_surrogate_metadata(item, path=f"{path}[{index}]")
                for index, item in enumerate(value)
            ]
        raise ValueError(
            f"unsupported surrogate metadata value at {path}: {type(value).__name__}"
        )

    @staticmethod
    def _semantic_state_int(
        value: object,
        *,
        path: str,
        minimum: int | None = None,
    ) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path} must be an integer")
        result = int(value)
        if minimum is not None and result < minimum:
            raise ValueError(f"{path} must be at least {minimum}")
        return result

    @staticmethod
    def _semantic_state_float(value: object, *, path: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} must be a number")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{path} must be finite")
        return result

    @staticmethod
    def _require_semantic_keys(
        value: object,
        expected: set[str],
        *,
        path: str,
    ) -> Mapping[str, object]:
        if not isinstance(value, Mapping):
            raise ValueError(f"{path} must be a mapping")
        actual = set(value)
        if actual != expected:
            raise ValueError(
                f"{path} keys mismatch: expected={sorted(expected)} got={sorted(actual)}"
            )
        return value

    @staticmethod
    def _validate_semantic_tensor(
        value: object,
        reference: torch.Tensor,
        *,
        path: str,
        require_same_dtype: bool = True,
    ) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{path} must be a tensor")
        if tuple(value.shape) != tuple(reference.shape):
            raise ValueError(
                f"{path} shape mismatch: expected={tuple(reference.shape)} "
                f"got={tuple(value.shape)}"
            )
        if require_same_dtype and value.dtype != reference.dtype:
            raise ValueError(
                f"{path} dtype mismatch: expected={reference.dtype} got={value.dtype}"
            )
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{path} contains non-finite values")
        return value.detach().contiguous().cpu().clone()

    def _validate_surrogate_manifest_for_latent(
        self,
        manifest: object,
        *,
        expected_latent_version: int,
        expert_idx: int | None,
        path: str,
    ) -> dict[str, object]:
        if not isinstance(manifest, Mapping):
            raise ValueError(f"{path} must be a mapping")
        cloned = self._clone_surrogate_metadata(manifest, path=path)
        assert isinstance(cloned, dict)
        if "latent_version" not in cloned:
            raise ValueError(f"{path} is missing latent_version")
        manifest_latent_version = self._semantic_state_int(
            cloned["latent_version"],
            path=f"{path}.latent_version",
            minimum=0,
        )
        if manifest_latent_version != int(expected_latent_version):
            raise ValueError(
                f"latent-incompatible surrogate manifest at {path}: "
                f"expected={expected_latent_version} got={manifest_latent_version}"
            )
        if "version" not in cloned:
            raise ValueError(f"{path} is missing version")
        self._semantic_state_int(
            cloned["version"],
            path=f"{path}.version",
            minimum=0,
        )
        if "base_version" in cloned:
            self._semantic_state_int(
                cloned["base_version"],
                path=f"{path}.base_version",
                minimum=0,
            )
        if "layer_index" in cloned:
            layer_index = self._semantic_state_int(
                cloned["layer_index"],
                path=f"{path}.layer_index",
                minimum=0,
            )
            if layer_index != self.moe_idx:
                raise ValueError(
                    f"surrogate manifest layer mismatch at {path}: "
                    f"expected={self.moe_idx} got={layer_index}"
                )
        if "expert_id" in cloned:
            manifest_expert = self._semantic_state_int(
                cloned["expert_id"],
                path=f"{path}.expert_id",
                minimum=0,
            )
            if expert_idx is not None and manifest_expert != int(expert_idx):
                raise ValueError(
                    f"surrogate manifest expert mismatch at {path}: "
                    f"expected={expert_idx} got={manifest_expert}"
                )
        if "surrogate_rank" in cloned:
            manifest_rank = self._semantic_state_int(
                cloned["surrogate_rank"],
                path=f"{path}.surrogate_rank",
                minimum=1,
            )
            expected_rank = int(self._surr_W_down_buf.shape[-1])
            if manifest_rank != expected_rank:
                raise ValueError(
                    f"surrogate manifest rank mismatch at {path}: "
                    f"expected={expected_rank} got={manifest_rank}"
                )
        expected_rho_s = (
            1.0 / float(self._inverse_owner_scale)
            if self._router_score_cv_rho is None
            else float(self._router_score_cv_rho)
        )
        estimator_fields = {
            "rho_s": expected_rho_s,
            "rho_x": float(self._expert_input_vjp_rho),
            "inverse_owner_scale": float(self._inverse_owner_scale),
        }
        for name, expected in estimator_fields.items():
            if name not in cloned:
                raise ValueError(f"{path} is missing {name}")
            actual = self._semantic_state_float(
                cloned[name],
                path=f"{path}.{name}",
            )
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"estimator-incompatible surrogate manifest at {path}: "
                    f"{name} expected={expected} got={actual}"
                )
        return cloned

    def validate_surrogate_manifest_compatibility(
        self,
        manifest: Mapping[str, object],
        *,
        expert_idx: int | None = None,
    ) -> None:
        """Fail closed when publication metadata targets another latent basis."""

        self._validate_surrogate_manifest_for_latent(
            manifest,
            expected_latent_version=self._surrogate_latent_version,
            expert_idx=expert_idx,
            path="manifest",
        )

    @torch.no_grad()
    def record_surrogate_publication(
        self,
        expert_idx: int,
        manifest: Mapping[str, object],
        *,
        previous_surrogate_state: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Record provenance after an already-validated row install commits."""

        with self._surrogate_semantic_lock:
            expert_idx = int(expert_idx)
            validated = self._validate_surrogate_manifest_for_latent(
                manifest,
                expected_latent_version=self._surrogate_latent_version,
                expert_idx=expert_idx,
                path=f"publication_provenance[{expert_idx}]",
            )
            installed_version = int(self._surr_version_buf[expert_idx])
            if int(validated["version"]) != installed_version:
                raise ValueError(
                    "surrogate publication provenance version does not match "
                    f"installed row: {validated['version']} != {installed_version}"
                )
            self._surr_latent_version_buf[expert_idx].fill_(
                self._surrogate_latent_version
            )
            self._surrogate_publication_provenance[expert_idx] = validated
            if {
                "published_mean_error",
                "candidate_mean_error",
                "bytes_estimate",
            }.issubset(validated):
                self._record_accepted_publication_governor(
                    expert_idx,
                    baseline_error=float(validated["published_mean_error"]),
                    expected_error=float(validated["candidate_mean_error"]),
                    payload_bytes=int(validated["bytes_estimate"]),
                    previous_surrogate_state=previous_surrogate_state,
                )

    @torch.no_grad()
    def reset_surrogate_publication_namespace(self) -> None:
        """Start a recovery generation without changing estimator tensors."""

        with self._surrogate_semantic_lock:
            self._surr_version_buf.zero_()
            self._surr_age_buf.zero_()
            self._surr_last_exchange_version_buf.fill_(-1)
            self._surr_latent_version_buf.fill_(self._surrogate_latent_version)
            self._surr_trigger_armed_buf.fill_(True)
            self._surrogate_publication_provenance.clear()
            self._last_surrogate_transaction_manifests.clear()
            self._pending_surrogate_transaction_manifests.clear()
            self._pending_surrogate_transaction_payloads.clear()
            self._pending_surrogate_publications.clear()
            self._surrogate_compression_ef.clear()
            self._pending_surrogate_compression_ef.clear()
            self._surrogate_publication_wave_index = 0
            self._surrogate_post_apply_audits.clear()
            self._surrogate_post_apply_reference_factors.clear()
            self._surrogate_governor_counters = {
                key: 0.0 for key in self._surrogate_governor_counters
            }
            self._last_surrogate_publication_stats = {}
            self._last_surrogate_publication_wave_stats = {}
            self._last_surrogate_health_stats = {}
            self.invalidate_surrogate_cache()

    def _record_accepted_publication_governor(
        self,
        expert_idx: int,
        *,
        baseline_error: float,
        expected_error: float,
        payload_bytes: int,
        previous_surrogate_state: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Arm one post-apply audit only after a publication is installed."""

        if not (
            math.isfinite(float(baseline_error))
            and math.isfinite(float(expected_error))
        ):
            raise ValueError("publication audit errors must be finite")
        if int(payload_bytes) < 0:
            raise ValueError("publication audit bytes must be nonnegative")
        expert_idx = int(expert_idx)
        self._surrogate_post_apply_audits[expert_idx] = {
            "baseline_error": float(baseline_error),
            "expected_error": float(expected_error),
            "bytes": float(payload_bytes),
        }
        if previous_surrogate_state is None:
            self._surrogate_post_apply_reference_factors.pop(expert_idx, None)
        else:
            self._surrogate_post_apply_reference_factors[expert_idx] = (
                self._clone_surrogate_parameter_snapshot(
                    expert_idx,
                    previous_surrogate_state,
                    path=f"post_apply_reference[{expert_idx}]",
                )
            )
        self._surrogate_governor_counters["accepted_bytes"] += float(
            payload_bytes
        )
        if self._surrogate_event_min_raw_health > 0.0:
            self._surr_trigger_armed_buf[expert_idx].fill_(False)

    def _clone_surrogate_parameter_snapshot(
        self,
        expert_idx: int,
        values: Mapping[str, torch.Tensor],
        *,
        path: str,
    ) -> dict[str, torch.Tensor]:
        """Validate and retain one displaced surrogate function on CPU."""

        layout = self._surrogate_parameter_layout(int(expert_idx))
        if set(values) != set(layout):
            raise ValueError(
                f"{path} parameter layout mismatch: "
                f"expected={sorted(layout)} got={sorted(values)}"
            )
        return {
            name: self._validate_semantic_tensor(
                values[name],
                reference,
                path=f"{path}.{name}",
            )
            for name, reference in layout.items()
        }

    def snapshot_surrogate_parameters(
        self,
        expert_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Return an immutable CPU snapshot of one currently installed row."""

        layout = self._surrogate_parameter_layout(int(expert_idx))
        return self._clone_surrogate_parameter_snapshot(
            int(expert_idx),
            layout,
            path=f"surrogate_snapshot[{int(expert_idx)}]",
        )

    @staticmethod
    def _surrogate_snapshot_output(
        inputs: torch.Tensor,
        snapshot: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        down = snapshot["down_proj.weight"].to(
            device=inputs.device,
            dtype=inputs.dtype,
        )
        up = snapshot["up_proj.weight"].to(
            device=inputs.device,
            dtype=inputs.dtype,
        )
        output = torch.relu(inputs @ down.T).square() @ up.T
        if "gain" in snapshot:
            gain = snapshot["gain"].to(
                device=inputs.device,
                dtype=inputs.dtype,
            )
            offset = snapshot["offset"].to(
                device=inputs.device,
                dtype=inputs.dtype,
            )
            output = output * gain + offset
        return output

    @torch.no_grad()
    def _consume_surrogate_post_apply_audit(
        self,
        expert_idx: int,
        *,
        published_mean_error: float,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        route_weights: torch.Tensor,
        downstream_covectors: torch.Tensor,
        selected_logits: torch.Tensor,
        selected_slots: torch.Tensor,
    ) -> dict[str, float]:
        """Compare the installed and displaced functions on one future window."""

        expert_idx = int(expert_idx)
        prior_audit = self._surrogate_post_apply_audits.pop(expert_idx, None)
        previous = self._surrogate_post_apply_reference_factors.pop(
            expert_idx,
            None,
        )
        if prior_audit is None:
            return {}

        result = {
            "retrospective_comparable": 0.0,
            "retrospective_admission_baseline_total": float(
                prior_audit["baseline_error"]
            ),
            "retrospective_admission_expected_total": float(
                prior_audit["expected_error"]
            ),
        }
        # Audit references are intentionally transient telemetry state. A
        # semantic restore can therefore skip one audit rather than compare
        # against the stale admission-time scalar.
        if previous is None:
            return result

        from mesh.model.parallax_evolution import surrogate_health_components

        previous_output = self._surrogate_snapshot_output(inputs, previous)
        previous_components = surrogate_health_components(
            targets,
            previous_output,
            route_weights,
            downstream_covectors,
            selected_logits=selected_logits,
            selected_slot=selected_slots,
            router_scaling_factor=float(self.router.scaling_factor),
        )
        previous_mean = float(previous_components["total"].mean())
        current_mean = float(published_mean_error)
        admission_baseline = float(prior_audit["baseline_error"])
        self._surrogate_governor_counters["audited"] += 1.0
        false_publication = current_mean >= previous_mean
        if false_publication:
            self._surrogate_governor_counters["false_publications"] += 1.0
            self._surrogate_governor_counters["wasted_bytes"] += float(
                prior_audit["bytes"]
            )
        result.update(
            {
                "retrospective_comparable": 1.0,
                "retrospective_previous_total": previous_mean,
                "retrospective_improvement": previous_mean - current_mean,
                "retrospective_false_publication": float(false_publication),
                "retrospective_target_drift_ratio": (
                    previous_mean - admission_baseline
                )
                / max(abs(admission_baseline), 1e-8),
            }
        )
        return result

    def _validate_compression_error_feedback(
        self,
        residuals: object,
        *,
        path: str,
    ) -> dict[int, dict[str, torch.Tensor]]:
        if not isinstance(residuals, Mapping):
            raise ValueError(f"{path} must be a mapping")
        validated: dict[int, dict[str, torch.Tensor]] = {}
        for raw_expert_idx, raw_values in residuals.items():
            expert_idx = self._semantic_state_int(
                raw_expert_idx,
                path=f"{path}.expert_id",
                minimum=0,
            )
            layout = self._surrogate_parameter_layout(expert_idx)
            if not isinstance(raw_values, Mapping):
                raise ValueError(f"{path}[{expert_idx}] must be a mapping")
            unknown = set(raw_values).difference(layout)
            if unknown:
                raise ValueError(
                    f"unknown compression EF tensors for expert {expert_idx}: "
                    f"{sorted(unknown)}"
                )
            expert_values: dict[str, torch.Tensor] = {}
            for name, value in raw_values.items():
                reference = layout[name]
                residual = self._validate_semantic_tensor(
                    value,
                    reference,
                    path=f"{path}[{expert_idx}].{name}",
                    require_same_dtype=False,
                )
                if not residual.is_floating_point():
                    raise ValueError(
                        f"{path}[{expert_idx}].{name} must be floating point"
                    )
                expert_values[name] = residual
            validated[expert_idx] = expert_values
        return validated

    def set_surrogate_compression_error_feedback(
        self,
        residuals: Mapping[int, Mapping[str, torch.Tensor]],
    ) -> None:
        """Replace layer-local compression residuals with validated CPU copies."""

        with self._surrogate_semantic_lock:
            self._surrogate_compression_ef = self._validate_compression_error_feedback(
                residuals,
                path="compression_error_feedback",
            )

    def _export_pending_surrogate_candidates(self) -> list[dict[str, object]]:
        exported: list[dict[str, object]] = []
        for index, candidate in enumerate(self._pending_surrogate_publications):
            if not isinstance(candidate, tuple) or len(candidate) != 8:
                raise RuntimeError(
                    f"pending surrogate candidate {index} has an invalid layout"
                )
            (
                row,
                expert_idx,
                candidate_down,
                candidate_up,
                candidate_gain,
                candidate_offset,
                latent_version,
                decision,
            ) = candidate
            exported.append(
                {
                    "row": int(row),
                    "expert_id": int(expert_idx),
                    "down": candidate_down.detach().contiguous().cpu().clone(),
                    "up": candidate_up.detach().contiguous().cpu().clone(),
                    "gain": (
                        None
                        if candidate_gain is None
                        else candidate_gain.detach().contiguous().cpu().clone()
                    ),
                    "offset": (
                        None
                        if candidate_offset is None
                        else candidate_offset.detach().contiguous().cpu().clone()
                    ),
                    "latent_version": int(latent_version),
                    "decision": deepcopy(decision),
                }
            )
        return exported

    def export_surrogate_semantic_state(self) -> dict[str, object]:
        """Export the complete published surrogate namespace without real experts."""

        with self._surrogate_semantic_lock:
            if self._pending_surrogate_compression_ef:
                raise RuntimeError(
                    "cannot export surrogate semantic state while compression EF "
                    "transactions are in flight"
                )
            geometry = self._surrogate_semantic_geometry()
            published_bank = {
                "routed_down": self._surr_W_down_buf.detach().contiguous().cpu().clone(),
                "routed_up": self._surr_W_up_buf.detach().contiguous().cpu().clone(),
                "shared_down": (
                    self._shared_surr_W_down_buf.detach().contiguous().cpu().clone()
                ),
                "shared_up": (
                    self._shared_surr_W_up_buf.detach().contiguous().cpu().clone()
                ),
            }
            if self._surrogate_affine:
                published_bank["routed_gain"] = (
                    self._surr_gain_buf.detach().contiguous().cpu().clone()
                )
                published_bank["routed_offset"] = (
                    self._surr_offset_buf.detach().contiguous().cpu().clone()
                )

            from mesh.model.parallax_evolution import tensor_checksum

            bank_checksum = tensor_checksum(
                *(published_bank[name] for name in sorted(published_bank))
            )

            def _manifest_map(
                values: Mapping[int, Mapping[str, object]],
                *,
                path: str,
                published_latent_versions: torch.Tensor | None = None,
            ) -> dict[int, dict[str, object]]:
                return {
                    int(expert_idx): self._validate_surrogate_manifest_for_latent(
                        manifest,
                        expected_latent_version=(
                            self._surrogate_latent_version
                            if published_latent_versions is None
                            else int(published_latent_versions[int(expert_idx)])
                        ),
                        expert_idx=int(expert_idx),
                        path=f"{path}[{expert_idx}]",
                    )
                    for expert_idx, manifest in values.items()
                }

            pending_manifests = _manifest_map(
                self._pending_surrogate_transaction_manifests,
                path="publication.pending_manifests",
            )
            pending_payloads: dict[int, dict[str, torch.Tensor]] = {}
            for expert_idx, payload in self._pending_surrogate_transaction_payloads.items():
                layout = self._surrogate_parameter_layout(int(expert_idx))
                if set(payload) != set(layout):
                    raise RuntimeError(
                        f"pending surrogate payload {expert_idx} is incomplete"
                    )
                pending_payloads[int(expert_idx)] = {
                    name: self._validate_semantic_tensor(
                        payload[name],
                        reference,
                        path=f"publication.pending_payloads[{expert_idx}].{name}",
                    )
                    for name, reference in layout.items()
                }
            if not set(pending_payloads).issubset(pending_manifests):
                raise RuntimeError(
                    "pending surrogate payload has no corresponding manifest"
                )

            compression_ef = self._validate_compression_error_feedback(
                self._surrogate_compression_ef,
                path="compression_error_feedback.residuals",
            )
            return {
                "format": self._SURROGATE_SEMANTIC_STATE_FORMAT,
                "schema_version": self._SURROGATE_SEMANTIC_STATE_VERSION,
                "geometry": geometry,
                "latent_version": int(self._surrogate_latent_version),
                "published_bank": published_bank,
                "published_bank_checksum": bank_checksum,
                "versions": {
                    "expert": self._surr_version_buf.detach().cpu().clone(),
                    "age": self._surr_age_buf.detach().cpu().clone(),
                    "last_exchange": (
                        self._surr_last_exchange_version_buf.detach().cpu().clone()
                    ),
                    "published_latent": (
                        self._surr_latent_version_buf.detach().cpu().clone()
                    ),
                },
                "publication": {
                    "provenance": _manifest_map(
                        self._surrogate_publication_provenance,
                        path="publication.provenance",
                        published_latent_versions=self._surr_latent_version_buf,
                    ),
                    "last_manifests": _manifest_map(
                        self._last_surrogate_transaction_manifests,
                        path="publication.last_manifests",
                    ),
                    "pending_manifests": pending_manifests,
                    "pending_payloads": pending_payloads,
                    "pending_candidates": self._export_pending_surrogate_candidates(),
                    "governor": {
                        "wave_index": int(self._surrogate_publication_wave_index),
                        "trigger_armed": (
                            self._surr_trigger_armed_buf.detach().cpu().clone()
                        ),
                        "post_apply_audits": deepcopy(
                            self._surrogate_post_apply_audits
                        ),
                        "counters": dict(self._surrogate_governor_counters),
                    },
                },
                "compression_error_feedback": {
                    "latent_version": int(self._surrogate_latent_version),
                    "residuals": compression_ef,
                },
            }

    def _load_manifest_map(
        self,
        value: object,
        *,
        expected_latent_version: int,
        path: str,
        published_latent_versions: torch.Tensor | None = None,
    ) -> dict[int, dict[str, object]]:
        if not isinstance(value, Mapping):
            raise ValueError(f"{path} must be a mapping")
        result: dict[int, dict[str, object]] = {}
        for raw_expert_idx, manifest in value.items():
            expert_idx = self._semantic_state_int(
                raw_expert_idx,
                path=f"{path}.expert_id",
                minimum=0,
            )
            if expert_idx >= self.n_routed_experts:
                raise ValueError(f"{path} expert index out of range: {expert_idx}")
            result[expert_idx] = self._validate_surrogate_manifest_for_latent(
                manifest,
                expected_latent_version=(
                    expected_latent_version
                    if published_latent_versions is None
                    else int(published_latent_versions[expert_idx])
                ),
                expert_idx=expert_idx,
                path=f"{path}[{expert_idx}]",
            )
        return result

    def _load_pending_surrogate_candidates(
        self,
        value: object,
        *,
        expected_latent_version: int,
    ) -> list[tuple]:
        if not isinstance(value, list):
            raise ValueError("publication.pending_candidates must be a list")
        from mesh.model.parallax_evolution import PublicationDecision

        candidates: list[tuple] = []
        for index, raw_candidate in enumerate(value):
            path = f"publication.pending_candidates[{index}]"
            candidate = self._require_semantic_keys(
                raw_candidate,
                {
                    "row",
                    "expert_id",
                    "down",
                    "up",
                    "gain",
                    "offset",
                    "latent_version",
                    "decision",
                },
                path=path,
            )
            row = self._semantic_state_int(
                candidate["row"],
                path=f"{path}.row",
                minimum=0,
            )
            expert_idx = self._semantic_state_int(
                candidate["expert_id"],
                path=f"{path}.expert_id",
                minimum=0,
            )
            if expert_idx >= self.n_routed_experts:
                raise ValueError(f"{path}.expert_id is out of range")
            latent_version = self._semantic_state_int(
                candidate["latent_version"],
                path=f"{path}.latent_version",
                minimum=0,
            )
            if latent_version != expected_latent_version:
                raise ValueError(
                    f"latent-incompatible pending surrogate candidate at {path}"
                )
            down = self._validate_semantic_tensor(
                candidate["down"],
                self._surr_W_down_buf[expert_idx],
                path=f"{path}.down",
            )
            up = self._validate_semantic_tensor(
                candidate["up"],
                self._surr_W_up_buf[expert_idx],
                path=f"{path}.up",
            )
            gain = candidate["gain"]
            offset = candidate["offset"]
            if self._surrogate_affine:
                gain = self._validate_semantic_tensor(
                    gain,
                    self._surr_gain_buf[expert_idx],
                    path=f"{path}.gain",
                )
                offset = self._validate_semantic_tensor(
                    offset,
                    self._surr_offset_buf[expert_idx],
                    path=f"{path}.offset",
                )
            elif gain is not None or offset is not None:
                raise ValueError(f"{path} has affine tensors for a non-affine layer")
            decision = candidate["decision"]
            if decision is not None and not isinstance(decision, PublicationDecision):
                raise ValueError(f"{path}.decision has an invalid type")
            device = self._surr_W_down_buf.device
            candidates.append(
                (
                    row,
                    expert_idx,
                    down.to(device),
                    up.to(device),
                    None if gain is None else gain.to(device),
                    None if offset is None else offset.to(device),
                    latent_version,
                    deepcopy(decision),
                )
            )
        return candidates

    @torch.no_grad()
    def load_surrogate_semantic_state(self, state: Mapping[str, object]) -> None:
        """Validate then atomically restore an exported surrogate namespace."""

        with self._surrogate_semantic_lock:
            state = self._require_semantic_keys(
                state,
                {
                    "format",
                    "schema_version",
                    "geometry",
                    "latent_version",
                    "published_bank",
                    "published_bank_checksum",
                    "versions",
                    "publication",
                    "compression_error_feedback",
                },
                path="surrogate_semantic_state",
            )
            if state["format"] != self._SURROGATE_SEMANTIC_STATE_FORMAT:
                raise ValueError("unsupported surrogate semantic state format")
            schema_version = self._semantic_state_int(
                state["schema_version"],
                path="schema_version",
                minimum=1,
            )
            if schema_version != self._SURROGATE_SEMANTIC_STATE_VERSION:
                raise ValueError(
                    f"unsupported surrogate semantic state schema: {schema_version}"
                )
            geometry = self._require_semantic_keys(
                state["geometry"],
                set(self._surrogate_semantic_geometry()),
                path="geometry",
            )
            expected_geometry = self._surrogate_semantic_geometry()
            if dict(geometry) != expected_geometry:
                mismatches = {
                    key: (expected_geometry[key], geometry[key])
                    for key in expected_geometry
                    if geometry[key] != expected_geometry[key]
                }
                raise ValueError(f"surrogate semantic geometry mismatch: {mismatches}")
            latent_version = self._semantic_state_int(
                state["latent_version"],
                path="latent_version",
                minimum=0,
            )

            bank_references = {
                "routed_down": self._surr_W_down_buf,
                "routed_up": self._surr_W_up_buf,
                "shared_down": self._shared_surr_W_down_buf,
                "shared_up": self._shared_surr_W_up_buf,
            }
            if self._surrogate_affine:
                bank_references["routed_gain"] = self._surr_gain_buf
                bank_references["routed_offset"] = self._surr_offset_buf
            bank = self._require_semantic_keys(
                state["published_bank"],
                set(bank_references),
                path="published_bank",
            )
            validated_bank = {
                name: self._validate_semantic_tensor(
                    bank[name],
                    reference,
                    path=f"published_bank.{name}",
                )
                for name, reference in bank_references.items()
            }
            from mesh.model.parallax_evolution import tensor_checksum

            actual_checksum = tensor_checksum(
                *(validated_bank[name] for name in sorted(validated_bank))
            )
            if actual_checksum != state["published_bank_checksum"]:
                raise ValueError("published surrogate bank checksum mismatch")

            version_references = {
                "expert": self._surr_version_buf,
                "age": self._surr_age_buf,
                "last_exchange": self._surr_last_exchange_version_buf,
                "published_latent": self._surr_latent_version_buf,
            }
            raw_versions = self._require_semantic_keys(
                state["versions"],
                set(version_references),
                path="versions",
            )
            versions = {
                name: self._validate_semantic_tensor(
                    raw_versions[name],
                    reference,
                    path=f"versions.{name}",
                )
                for name, reference in version_references.items()
            }
            if bool((versions["expert"] < 0).any()):
                raise ValueError("versions.expert contains a negative version")
            if bool((versions["age"] < 0).any()):
                raise ValueError("versions.age contains a negative age")
            if bool((versions["last_exchange"] < -1).any()):
                raise ValueError("versions.last_exchange contains an invalid version")
            if bool((versions["last_exchange"] > versions["expert"]).any()):
                raise ValueError("last exchanged surrogate version exceeds local version")
            if bool((versions["published_latent"] < 0).any()) or bool(
                (versions["published_latent"] > latent_version).any()
            ):
                raise ValueError("published surrogate latent provenance is invalid")

            publication = self._require_semantic_keys(
                state["publication"],
                {
                    "provenance",
                    "last_manifests",
                    "pending_manifests",
                    "pending_payloads",
                    "pending_candidates",
                    "governor",
                },
                path="publication",
            )
            provenance = self._load_manifest_map(
                publication["provenance"],
                expected_latent_version=latent_version,
                path="publication.provenance",
                published_latent_versions=versions["published_latent"],
            )
            for expert_idx, manifest in provenance.items():
                if int(manifest["version"]) != int(versions["expert"][expert_idx]):
                    raise ValueError(
                        "publication provenance version disagrees with expert version"
                    )
                if int(manifest["latent_version"]) != int(
                    versions["published_latent"][expert_idx]
                ):
                    raise ValueError(
                        "publication provenance disagrees with row latent version"
                    )
            last_manifests = self._load_manifest_map(
                publication["last_manifests"],
                expected_latent_version=latent_version,
                path="publication.last_manifests",
            )
            pending_manifests = self._load_manifest_map(
                publication["pending_manifests"],
                expected_latent_version=latent_version,
                path="publication.pending_manifests",
            )
            raw_pending_payloads = publication["pending_payloads"]
            if not isinstance(raw_pending_payloads, Mapping):
                raise ValueError("publication.pending_payloads must be a mapping")
            pending_payloads: dict[int, dict[str, torch.Tensor]] = {}
            for raw_expert_idx, raw_payload in raw_pending_payloads.items():
                expert_idx = self._semantic_state_int(
                    raw_expert_idx,
                    path="publication.pending_payloads.expert_id",
                    minimum=0,
                )
                layout = self._surrogate_parameter_layout(expert_idx)
                payload = self._require_semantic_keys(
                    raw_payload,
                    set(layout),
                    path=f"publication.pending_payloads[{expert_idx}]",
                )
                pending_payloads[expert_idx] = {
                    name: self._validate_semantic_tensor(
                        payload[name],
                        reference,
                        path=f"publication.pending_payloads[{expert_idx}].{name}",
                    ).to(reference.device)
                    for name, reference in layout.items()
                }
            if not set(pending_payloads).issubset(pending_manifests):
                raise ValueError(
                    "pending surrogate payload has no corresponding manifest"
                )
            for expert_idx, manifest in pending_manifests.items():
                local_version = int(versions["expert"][expert_idx])
                base_version = int(manifest.get("base_version", -1))
                manifest_version = int(manifest["version"])
                if expert_idx in pending_payloads:
                    if base_version != local_version:
                        raise ValueError(
                            "pending surrogate manifest has a stale base version"
                        )
                    if manifest_version <= local_version:
                        raise ValueError(
                            "pending surrogate manifest version is not monotonic"
                        )
                elif manifest_version != local_version or base_version >= local_version:
                    raise ValueError(
                        "installed pending surrogate manifest disagrees with local version"
                    )
            pending_candidates = self._load_pending_surrogate_candidates(
                publication["pending_candidates"],
                expected_latent_version=latent_version,
            )
            governor = self._require_semantic_keys(
                publication["governor"],
                {
                    "wave_index",
                    "trigger_armed",
                    "post_apply_audits",
                    "counters",
                },
                path="publication.governor",
            )
            governor_wave_index = self._semantic_state_int(
                governor["wave_index"],
                path="publication.governor.wave_index",
                minimum=0,
            )
            trigger_armed = self._validate_semantic_tensor(
                governor["trigger_armed"],
                self._surr_trigger_armed_buf,
                path="publication.governor.trigger_armed",
            )
            raw_audits = governor["post_apply_audits"]
            if not isinstance(raw_audits, Mapping):
                raise ValueError(
                    "publication.governor.post_apply_audits must be a mapping"
                )
            post_apply_audits: dict[int, dict[str, float]] = {}
            for raw_expert_idx, raw_audit in raw_audits.items():
                expert_idx = self._semantic_state_int(
                    raw_expert_idx,
                    path="publication.governor.post_apply_audits.expert_id",
                    minimum=0,
                )
                if expert_idx >= self.n_routed_experts:
                    raise ValueError("post-apply audit expert is out of range")
                audit = self._require_semantic_keys(
                    raw_audit,
                    {"baseline_error", "expected_error", "bytes"},
                    path=f"publication.governor.post_apply_audits[{expert_idx}]",
                )
                post_apply_audits[expert_idx] = {
                    name: self._semantic_state_float(
                        audit[name],
                        path=(
                            "publication.governor.post_apply_audits"
                            f"[{expert_idx}].{name}"
                        ),
                    )
                    for name in ("baseline_error", "expected_error", "bytes")
                }
                if post_apply_audits[expert_idx]["bytes"] < 0.0:
                    raise ValueError("post-apply audit byte count must be nonnegative")
            raw_counters = self._require_semantic_keys(
                governor["counters"],
                set(self._surrogate_governor_counters),
                path="publication.governor.counters",
            )
            governor_counters = {
                name: self._semantic_state_float(
                    raw_counters[name],
                    path=f"publication.governor.counters.{name}",
                )
                for name in self._surrogate_governor_counters
            }
            if any(value < 0.0 for value in governor_counters.values()):
                raise ValueError("publication governor counters must be nonnegative")

            compression = self._require_semantic_keys(
                state["compression_error_feedback"],
                {"latent_version", "residuals"},
                path="compression_error_feedback",
            )
            compression_latent_version = self._semantic_state_int(
                compression["latent_version"],
                path="compression_error_feedback.latent_version",
                minimum=0,
            )
            if compression_latent_version != latent_version:
                raise ValueError("compression EF latent version mismatch")
            compression_ef = self._validate_compression_error_feedback(
                compression["residuals"],
                path="compression_error_feedback.residuals",
            )

            for name, reference in bank_references.items():
                reference.copy_(validated_bank[name].to(reference.device))
            for name, reference in version_references.items():
                reference.copy_(versions[name].to(reference.device))
            self._surrogate_latent_version = latent_version
            self._surrogate_publication_provenance = provenance
            self._last_surrogate_transaction_manifests = last_manifests
            self._pending_surrogate_transaction_manifests = pending_manifests
            self._pending_surrogate_transaction_payloads = pending_payloads
            self._pending_surrogate_publications = pending_candidates
            self._surrogate_compression_ef = compression_ef
            self._pending_surrogate_compression_ef = {}
            self._surrogate_publication_wave_index = governor_wave_index
            self._surr_trigger_armed_buf.copy_(
                trigger_armed.to(self._surr_trigger_armed_buf.device)
            )
            self._surrogate_post_apply_audits = post_apply_audits
            # The displaced function snapshots are deliberately not part of
            # the semantic model checkpoint. Resume with an empty comparable
            # audit window instead of reusing admission scalars across moved
            # expert targets.
            self._surrogate_post_apply_reference_factors = {}
            self._surrogate_governor_counters = governor_counters
            self._last_surrogate_publication_stats = {}
            self._last_surrogate_publication_wave_stats = {}
            self._last_surrogate_health_stats = {}
            with self._cal_ring_lock:
                self._cal_ring_x.clear()
                self._cal_ring_indices.clear()
                self._cal_ring_latent_versions.clear()
                self._cal_ring_records.clear()
            self._cal_cache_x_flat = None
            self.invalidate_surrogate_cache()

    @torch.no_grad()
    def on_canonical_latent_update(
        self,
        version: int | None = None,
        *,
        preserve_functional_evidence: bool = False,
    ) -> int:
        """Advance the latent interface version.

        A true coordinate-basis replacement invalidates all calibration
        evidence and remains the default. Canonical optimizer updates to the
        input/output projections do not transform the numeric expert
        coordinate axes, however: old ``x -> E(x)`` samples remain valid
        function samples, with ordinary distribution staleness. Production H1
        synchronization may explicitly migrate that evidence and let the
        recency/error governor decide when it needs replacement.
        """

        with self._surrogate_semantic_lock:
            current = int(self._surrogate_latent_version)
            next_version = current + 1 if version is None else self._semantic_state_int(
                version,
                path="latent_version",
                minimum=0,
            )
            if next_version <= current:
                raise ValueError(
                    "canonical latent version must advance monotonically: "
                    f"current={current} requested={next_version}"
                )
            self._surrogate_latent_version = next_version
            if preserve_functional_evidence:
                if hasattr(self, "_surr_latent_version_buf"):
                    self._surr_latent_version_buf.fill_(next_version)

                def migrate_manifests(
                    manifests: dict[int, dict[str, object]],
                ) -> None:
                    for manifest in manifests.values():
                        manifest["latent_version"] = int(next_version)

                migrate_manifests(self._surrogate_publication_provenance)
                migrate_manifests(self._last_surrogate_transaction_manifests)
                migrate_manifests(self._pending_surrogate_transaction_manifests)
                # A grouped asynchronous fit releases this lock between
                # producing candidates and applying the cross-layer FDR/byte
                # decision. Clearing those candidates here creates a race in
                # which a coordinate-stable H1 update turns a completed fit
                # into ``no_candidate``. The expert coordinate system did not
                # change, so preserve the exact fit and held-out decision while
                # retagging only its semantic version. True basis changes take
                # the invalidating branch below and still discard everything.
                self._pending_surrogate_publications = [
                    (*candidate[:-2], next_version, candidate[-1])
                    for candidate in self._pending_surrogate_publications
                ]
                with self._cal_ring_lock:
                    self._cal_ring_latent_versions = deque(
                        [next_version] * len(self._cal_ring_latent_versions),
                        maxlen=self._cal_ring_latent_versions.maxlen,
                    )
                    for record in self._cal_ring_records:
                        record["latent_version"] = int(next_version)
                if hasattr(self, "_surr_age_buf") and self._surr_age_buf is not None:
                    self._surr_age_buf.add_(1)
                if (
                    hasattr(self, "_surr_trigger_armed_buf")
                    and self._surr_trigger_armed_buf is not None
                ):
                    self._surr_trigger_armed_buf.fill_(True)
                return next_version
            self._surrogate_evidence_invalidation_generation += 1
            with self._cal_ring_lock:
                self._cal_ring_x.clear()
                self._cal_ring_indices.clear()
                self._cal_ring_latent_versions.clear()
                self._cal_ring_records.clear()
            self._cal_cache_x_flat = None
            self._last_surrogate_publication_stats = {}
            self._last_surrogate_publication_wave_stats = {}
            self._last_surrogate_health_stats = {}
            self._last_surrogate_transaction_manifests = {}
            self._pending_surrogate_publications = []
            self._pending_surrogate_transaction_manifests = {}
            self._pending_surrogate_transaction_payloads = {}
            self._surrogate_compression_ef = {}
            self._pending_surrogate_compression_ef = {}
            self._surrogate_post_apply_audits = {}
            self._surrogate_post_apply_reference_factors = {}
            if hasattr(self, "_surr_age_buf") and self._surr_age_buf is not None:
                self._surr_age_buf.fill_(max(1, int(self._surrogate_event_max_age)))
            if (
                hasattr(self, "_surr_trigger_armed_buf")
                and self._surr_trigger_armed_buf is not None
            ):
                self._surr_trigger_armed_buf.fill_(True)
            return next_version

    def _resolve_surrogate_fit_latent_version(
        self,
        *,
        fit_latent_version: int,
        evidence_invalidation_generation: int,
    ) -> int | None:
        """Retag a fit across coordinate-stable updates or reject invalidated evidence."""

        if (
            int(evidence_invalidation_generation)
            != self._surrogate_evidence_invalidation_generation
        ):
            return None
        if int(fit_latent_version) > self._surrogate_latent_version:
            raise RuntimeError("surrogate fit latent version is ahead of the live model")
        return int(self._surrogate_latent_version)

    def _build_expert(self, i: int):
        """Construct routed expert ``i`` exactly as ``__init__`` would have.

        Both the RNG seed and the ambient default dtype are restored, because
        ``nn.Linear`` reads its dtype from ``torch.get_default_dtype()`` at
        construction time and deferral moves construction outside whatever
        ``set_default_dtype()`` window the caller established.
        """
        expert_cls, d_in, d_hid = self._expert_recipe
        seed = self._expert_seed_base + self._lazy_moe_idx * self.n_routed_experts + i
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(getattr(self, "_expert_init_dtype", prev_dtype))
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return expert_cls(d_in, d_hid)
        finally:
            torch.set_default_dtype(prev_dtype)

    def materialize_experts(self, expert_ids=None) -> int:
        """Build any experts deferred by ``lazy_expert_init``.

        Idempotent and safe to call from any consumer: returns 0 immediately
        when the layer was built eagerly or nothing is outstanding, so a stray
        access has a recovery path rather than an AttributeError.
        """
        pending = getattr(self, "_lazy_pending", None)
        if not pending:
            return 0
        ids = range(self.n_routed_experts) if expert_ids is None else expert_ids
        # Deferred weight source (mesh/runtime/export_init.py: continued
        # pretraining from a compact export): a hook ``(moe_idx, expert_id,
        # module)`` that lands the export's weights on the expert right after
        # its bit-identical seed construction, so the offload install that
        # called us quantizes the export's state, never the seed's.
        init_hook = getattr(self, "_deferred_expert_init", None)
        built = 0
        for i in ids:
            if i in pending and self.experts[i] is None:
                self.experts[i] = self._build_expert(i)
                if init_hook is not None:
                    init_hook(self._lazy_moe_idx, i, self.experts[i])
                pending.discard(i)
                built += 1
        return built

    def invalidate_ternary_cache(self, expert_idx: int | None = None):
        """Invalidate cached ternary-quantized weights for owned experts.

        Called after worker updates modify an expert's weights. Without this,
        the forward pass would use stale quantized weights.

        Args:
            expert_idx: Specific expert to invalidate, or None for all.
        """
        if expert_idx is None:
            self._ternary_cache_up.clear()
            self._ternary_cache_down.clear()
        else:
            self._ternary_cache_up.pop(expert_idx, None)
            self._ternary_cache_down.pop(expert_idx, None)

    def invalidate_owned_cache(self):
        """Invalidate stacked owned-expert weight cache (call after weight updates)."""
        self._owned_W_up_stacked = None
        self._owned_W_down_stacked = None
        self._global_to_local = None
        # Also invalidate packed stacks — expert weights may have changed
        self._packed_up_stack = None
        self._packed_down_stack = None
        self._alpha_up_stack = None
        self._alpha_down_stack = None

    def _build_packed_stacks(self, device: torch.device):
        """Stack packed uint8 expert data for lazy-dequant BMM.

        Called every forward when _force_owned_cache_rebuild is True (experts
        may have been repacked after weight updates). Stacks the packed_w and
        alpha from all owned TrainablePackedTernaryExpertMLP experts.

        Total size: ~56MB (uint8) vs 468MB (bf16 dequantized) for 128 experts.
        """

        from mesh.model.trainable_packed_ternary import TrainablePackedTernaryExpertMLP

        owned_list = (
            sorted(self._owned_experts)
            if self._owned_experts is not None
            else list(range(self.n_routed_experts))
        )

        # Verify all owned experts are TrainablePackedTernary
        for eid in owned_list:
            e = self.experts[eid]
            if e is not None and not isinstance(e, TrainablePackedTernaryExpertMLP):
                # Mixed types — can't use lazy dequant. Clear any stale state.
                self._packed_up_stack = None
                self._packed_down_stack = None
                self._use_lazy_dequant = False
                return

        # Find first non-None expert for dimensions
        e0 = None
        for eid in owned_list:
            if self.experts[eid] is not None:
                e0 = self.experts[eid]
                break
        if e0 is None:
            self._packed_up_stack = None
            self._packed_down_stack = None
            return

        up_packed_list = []
        up_alpha_list = []
        down_packed_list = []
        down_alpha_list = []

        for eid in owned_list:
            expert = self.experts[eid]
            if expert is None:
                # Zero-expert placeholder: pack zeros
                up_packed_list.append(torch.zeros_like(e0.up_proj.packed_w))
                up_alpha_list.append(torch.zeros(1, device=device, dtype=torch.float32))
                down_packed_list.append(torch.zeros_like(e0.down_proj.packed_w))
                down_alpha_list.append(torch.zeros(1, device=device, dtype=torch.float32))
            else:
                up_packed_list.append(expert.up_proj.packed_w)
                up_alpha_list.append(expert.up_proj.alpha.unsqueeze(0))
                down_packed_list.append(expert.down_proj.packed_w)
                down_alpha_list.append(expert.down_proj.alpha.unsqueeze(0))

        self._packed_up_stack = torch.stack(
            up_packed_list
        )  # (n_owned, packed_cols) or (n_owned, out, packed_cols)
        self._alpha_up_stack = torch.cat(up_alpha_list)  # (n_owned,)
        self._packed_down_stack = torch.stack(down_packed_list)
        self._alpha_down_stack = torch.cat(down_alpha_list)
        self._packed_out_features_up = e0.up_proj.out_features
        self._packed_in_features_up = e0.up_proj.in_features
        self._packed_out_features_down = e0.down_proj.out_features
        self._packed_in_features_down = e0.down_proj.in_features
        self._use_lazy_dequant = True

    def _build_surrogate_weight_cache(self, device: torch.device):
        """Build the execution view, folding affine gain into the up projection."""
        # Buffers follow .to() device moves, so they should already be on device.
        # If not (e.g., first call before .to()), move them.
        if self._surr_W_down_buf.device != device:
            self._surr_W_down_buf = self._surr_W_down_buf.to(device)
            self._surr_W_up_buf = self._surr_W_up_buf.to(device)
            if self._surr_gain_buf is not None:
                self._surr_gain_buf = self._surr_gain_buf.to(device)
                self._surr_offset_buf = self._surr_offset_buf.to(device)
        self._surr_W_down_cache = self._surr_W_down_buf
        if self._surr_gain_buf is None:
            self._surr_W_up_cache = self._surr_W_up_buf
        elif bool(torch.equal(self._surr_gain_buf, torch.ones_like(self._surr_gain_buf))):
            # New publications are stored in this canonical form, so this is
            # normally an alias and consumes no additional HBM.
            self._surr_W_up_cache = self._surr_W_up_buf
        else:
            # Compatibility for checkpoints created before gain folding.
            self._surr_W_up_cache = (
                self._surr_W_up_buf * self._surr_gain_buf.unsqueeze(1)
            ).contiguous()
        self._surr_gain_cache = None
        self._surr_offset_cache = self._surr_offset_buf

    def _surrogate_weight_cache_snapshot(
        self,
        device: torch.device,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Return one coherent, device-local surrogate execution view.

        The identity check also repairs plain Python cache aliases after
        ``Module.to()`` replaces registered buffers.  Returning locals keeps a
        graph-break resume from re-reading attributes that an asynchronous
        publication callback may refresh between owned and surrogate dispatch.
        """

        down = getattr(self, "_surr_W_down_cache", None)
        if (
            down is None
            or down.device != device
            or down is not self._surr_W_down_buf
        ):
            self._build_surrogate_weight_cache(device)
        return (
            self._surr_W_down_cache,
            self._surr_W_up_cache,
            self._surr_gain_cache,
            self._surr_offset_cache,
        )

    def _ensure_owned_weight_cache(self, device: torch.device):
        """Build or reuse stacked weight cache for OWNED experts only.

        Allocates (n_owned, d, hidden) tensors — NOT (n_routed, d, hidden).
        For 768 total experts with 96 owned, this saves 87% memory per layer.
        Builds _global_to_local mapping so forward code can remap global expert
        IDs to local indices into the stacked tensors.

        Called every forward but returns immediately if cache is valid.
        Invalidated by setting _owned_W_up_stacked = None (e.g. on weight update).
        """
        if self._owned_W_up_stacked is not None:
            # Cache exists — either from prefetch hook or a previous build.
            # With prefetch hooks + backward invalidation, the lifecycle is:
            #   backward hook clears → prefetch rebuilds → forward uses → inline clears
            # So if cache exists here, it was just built by prefetch for this forward.
            return

        from mesh.model.packed_ternary import PackedTernaryExpertMLP
        from mesh.model.trainable_packed_ternary import TrainablePackedTernaryExpertMLP

        # Determine which experts to cache: owned only (or all if no ownership set)
        owned_list = (
            sorted(self._owned_experts)
            if self._owned_experts is not None
            else list(range(self.n_routed_experts))
        )
        n_owned = len(owned_list)

        # Find first non-None expert to determine dimensions.
        # After _drop_non_owned_experts(), self.experts[0] may be None.
        e0 = None
        for eid in owned_list:
            if self.experts[eid] is not None:
                e0 = self.experts[eid]
                break
        if e0 is None:
            return  # No experts available to cache

        # Determine dims from first available expert
        if isinstance(e0, TrainablePackedTernaryExpertMLP):
            d_in = e0.up_proj.in_features
            hidden = e0.up_proj.out_features
        elif isinstance(e0, PackedTernaryExpertMLP):
            d_in = e0.in_features
            hidden = e0.out_features_up
        elif hasattr(e0, "up_proj"):
            d_in = e0.up_proj.weight.shape[1]
            hidden = e0.up_proj.weight.shape[0]
        else:
            return  # Can't cache unknown expert type

        dtype = torch.bfloat16

        # Build global → local index mapping
        if self._global_to_local is None:
            g2l = torch.full((self.n_routed_experts,), -1, dtype=torch.long, device=device)
            g2l[torch.tensor(owned_list, dtype=torch.long, device=device)] = torch.arange(
                n_owned, dtype=torch.long, device=device
            )
            self._global_to_local = g2l

        use_cache = self._enable_ternary_cache
        # When experts are on CPU (_force_owned_cache_rebuild), use torch.stack
        # for clean autograd through cross-device copies. Otherwise, use in-place
        # mutation for GPU experts (faster, no autograd needed for frozen experts).
        force_rebuild = getattr(self, "_force_owned_cache_rebuild", False)

        if force_rebuild:
            # Dequantize all owned experts (no per-expert autograd). Gradient flow
            # is handled by _BatchOwnedSTE which wraps the stacked result with a
            # single autograd node and does bulk non-blocking D2H in backward.
            up_list = []
            down_list = []
            for eid in owned_list:
                expert = self.experts[eid]
                if expert is None:
                    up_list.append(torch.zeros(d_in, hidden, dtype=dtype, device=device))
                    down_list.append(torch.zeros(hidden, d_in, dtype=dtype, device=device))
                elif isinstance(expert, TrainablePackedTernaryExpertMLP):
                    up_list.append(expert.dequantize_up().T.to(dtype=dtype, device=device))
                    down_list.append(expert.dequantize_down().T.to(dtype=dtype, device=device))
                elif hasattr(expert, "up_proj") and hasattr(expert.up_proj, "_ternary_quantize"):
                    up_w = expert.up_proj._ternary_quantize(expert.up_proj.weight)
                    down_w = expert.down_proj._ternary_quantize(expert.down_proj.weight)
                    up_list.append(up_w.T.to(dtype=dtype, device=device))
                    down_list.append(down_w.T.to(dtype=dtype, device=device))
                elif hasattr(expert, "up_proj"):
                    up_list.append(expert.up_proj.weight.T.to(dtype=dtype, device=device))
                    down_list.append(expert.down_proj.weight.T.to(dtype=dtype, device=device))
                else:
                    up_list.append(torch.zeros(d_in, hidden, dtype=dtype, device=device))
                    down_list.append(torch.zeros(hidden, d_in, dtype=dtype, device=device))
            W_up = torch.stack(up_list)
            W_down = torch.stack(down_list)

            # Wrap through _BatchOwnedSTE for gradient capture + non-blocking D2H.
            # Only in training mode (torch.is_grad_enabled()) — eval/calibration
            # doesn't need gradients.
            if torch.is_grad_enabled() and self._d2h_stream is not None:
                # Lazy-allocate staging buffers on first use
                if self._d2h_staging_up is None or self._d2h_staging_up.shape != W_up.shape:
                    self._d2h_staging_up = torch.zeros_like(
                        W_up
                    )  # GPU — staging is now the accumulator
                    self._d2h_staging_down = torch.zeros_like(W_down)
                    self._owned_expert_ids = owned_list
                W_up, W_down = _BatchOwnedSTE.apply(
                    self._batch_ste_dummy,
                    W_up,
                    W_down,
                    self._d2h_staging_up,
                    self._d2h_staging_down,
                    self._d2h_stream,
                    self._d2h_event,
                    self._d2h_staging_dirty,
                )
        else:
            W_up = torch.zeros(n_owned, d_in, hidden, dtype=dtype, device=device)
            W_down = torch.zeros(n_owned, hidden, d_in, dtype=dtype, device=device)

            for local_idx, eid in enumerate(owned_list):
                expert = self.experts[eid]
                if expert is None:
                    continue

                # Prefer ternary cache (already transposed)
                if use_cache and eid in self._ternary_cache_up:
                    W_up[local_idx] = self._ternary_cache_up[eid]
                    W_down[local_idx] = self._ternary_cache_down[eid]
                elif isinstance(expert, TrainablePackedTernaryExpertMLP):
                    # No autograd needed in frozen cache path — detached dequant
                    W_up[local_idx] = expert.dequantize_up().T.to(dtype)
                    W_down[local_idx] = expert.dequantize_down().T.to(dtype)
                    if use_cache:
                        self._ternary_cache_up[eid] = W_up[local_idx].detach()
                        self._ternary_cache_down[eid] = W_down[local_idx].detach()
                elif isinstance(expert, PackedTernaryExpertMLP):
                    up_w = expert.dequantize_up()
                    down_w = expert.dequantize_down()
                    W_up[local_idx] = up_w.T.to(dtype)
                    W_down[local_idx] = down_w.T.to(dtype)
                    if use_cache:
                        self._ternary_cache_up[eid] = W_up[local_idx].detach()
                        self._ternary_cache_down[eid] = W_down[local_idx].detach()
                elif hasattr(expert, "up_proj") and hasattr(expert.up_proj, "_ternary_quantize"):
                    up_w = expert.up_proj._ternary_quantize(expert.up_proj.weight)
                    down_w = expert.down_proj._ternary_quantize(expert.down_proj.weight)
                    W_up[local_idx] = up_w.T.to(dtype)
                    W_down[local_idx] = down_w.T.to(dtype)
                    if use_cache:
                        self._ternary_cache_up[eid] = W_up[local_idx].detach()
                        self._ternary_cache_down[eid] = W_down[local_idx].detach()
                elif hasattr(expert, "up_proj"):
                    W_up[local_idx] = expert.up_proj.weight.T.to(dtype)
                    W_down[local_idx] = expert.down_proj.weight.T.to(dtype)

        self._owned_W_up_stacked = W_up
        self._owned_W_down_stacked = W_down

    def _forward_frozen_exact_grouped(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run fully resident frozen experts through two batched GEMMs.

        Backbone-only sync experiments keep every exact routed expert resident
        but exclude expert weights from optimization. The generic fallback
        dispatches one expert at a time and repeatedly requantizes unchanged
        ternary weights, which makes those controls launch-bound. This path
        reuses the existing exact bf16 ternary cache and grouped BMM core while
        preserving gradients to the expert input and routing weights.

        ``None`` means the layer is not eligible and the caller must use the
        normal dispatch path.
        """
        if os.environ.get("MESH_FROZEN_EXPERT_GROUPED", "0") != "1":
            return None
        if self._surrogates is not None or getattr(self, "_offload_state", None) is not None:
            return None

        resident = [expert for expert in self.experts if expert is not None]
        if len(resident) != self.n_routed_experts:
            return None
        if any(param.requires_grad for expert in resident for param in expert.parameters()):
            return None

        device = expert_input.device
        self._ensure_owned_weight_cache(device)
        if self._owned_W_up_stacked is None or self._owned_W_down_stacked is None:
            return None

        n_tokens = expert_input.shape[0]
        top_k = indices.shape[1]
        flat_eids = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_tids = (
            torch.arange(n_tokens, device=device)
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )

        sort_idx = flat_eids.argsort(stable=True)
        sorted_eids = flat_eids[sort_idx]
        sorted_tids = flat_tids[sort_idx]
        sorted_weights = flat_weights[sort_idx]
        changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
        group_starts = torch.cat([sorted_eids.new_zeros(1), changes])
        group_ends = torch.cat(
            [changes, torch.tensor([sorted_eids.numel()], device=device)]
        )
        group_eids = sorted_eids[group_starts]
        group_sizes = group_ends - group_starts
        n_groups = int(group_starts.numel())
        max_group = int(group_sizes.max())

        group_idx = torch.zeros(sorted_eids.numel(), dtype=torch.long, device=device)
        if n_groups > 1:
            group_idx[group_starts[1:]] = 1
        group_idx = group_idx.cumsum(0)
        within_pos = torch.arange(sorted_eids.numel(), device=device) - group_starts[group_idx]

        local_eids = self._global_to_local[group_eids]
        return self._owned_bmm_core(
            expert_input,
            self._owned_W_up_stacked,
            self._owned_W_down_stacked,
            sorted_tids,
            sorted_weights,
            local_eids,
            group_idx,
            within_pos,
            n_groups,
            max_group,
        )

    def _forward_trainable_exact_grouped(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run resident trainable experts with differentiable grouped BMMs.

        This is an execution-only replacement for the Python per-expert loop.
        Expert weights are stacked through autograd, ternary STE is preserved,
        and the grouped custom backward returns input, router-weight, and expert
        weight gradients. ``None`` keeps unsupported configurations on their
        established dispatch path.
        """
        if os.environ.get("MESH_TRAINABLE_EXPERT_GROUPED", "0") != "1":
            return None
        if self._surrogates is not None or getattr(self, "_offload_state", None) is not None:
            return None

        resident = [expert for expert in self.experts if expert is not None]
        if len(resident) != self.n_routed_experts:
            return None
        stacked_parameters = tuple(
            parameter
            for parameter in (
                getattr(self.experts, "_mesh_stacked_up_weight", None),
                getattr(self.experts, "_mesh_stacked_down_weight", None),
                getattr(self.experts, "_mesh_stacked_gate_weight", None),
            )
            if parameter is not None
        )
        if not stacked_parameters and not any(
            param.requires_grad for expert in resident for param in expert.parameters()
        ):
            return None
        if stacked_parameters and not any(
            parameter.requires_grad for parameter in stacked_parameters
        ):
            return None
        if any(
            not hasattr(expert, "up_proj")
            or not hasattr(expert, "down_proj")
            or not hasattr(expert.up_proj, "weight")
            or not hasattr(expert.down_proj, "weight")
            or (
                hasattr(expert, "gate_proj")
                and not hasattr(expert.gate_proj, "weight")
            )
            for expert in resident
        ):
            return None
        use_swiglu = hasattr(resident[0], "gate_proj")
        if any(hasattr(expert, "gate_proj") != use_swiglu for expert in resident):
            return None

        from mesh.model.moe_grouped import grouped_bmm_moe_forward
        from mesh.model.ternary_expert import (
            TernaryExpertMLP,
            TernarySwiGLUExpertMLP,
        )

        ternary_types = (TernaryExpertMLP, TernarySwiGLUExpertMLP)
        ternary = isinstance(resident[0], ternary_types)
        if any(isinstance(expert, ternary_types) != ternary for expert in resident):
            return None
        chunk_size = max(1, int(os.environ.get("MESH_TRAINABLE_EXPERT_GROUPED_CHUNK", "8")))
        grad_accumulator = getattr(
            self,
            "_grouped_expert_grad_accumulator",
            None,
        )
        return grouped_bmm_moe_forward(
            expert_input,
            indices,
            weights,
            self.experts,
            self.n_routed_experts,
            ternary=ternary,
            chunk_size=chunk_size,
            grad_accumulator=grad_accumulator,
        )

    # ── Surrogate-aware forward helpers ──────────────────────────────

    def _surrogate_assignment_outputs(
        self,
        expert_input: torch.Tensor,
        flat_eids: torch.Tensor,
        flat_tids: torch.Tensor,
        *,
        enable_input_grad: bool,
    ) -> torch.Tensor:
        """Evaluate published surrogates once per assignment without factor expansion."""

        (
            surr_W_down_cache,
            surr_W_up_cache,
            surr_gain_cache,
            surr_offset_cache,
        ) = self._surrogate_weight_cache_snapshot(expert_input.device)
        if flat_eids.numel() == 0:
            return expert_input.new_empty((0, expert_input.shape[-1]))

        device = expert_input.device
        d_model = int(expert_input.shape[-1])
        sort_index = flat_eids.argsort(stable=True)
        sorted_eids = flat_eids.index_select(0, sort_index)
        sorted_tids = flat_tids.index_select(0, sort_index)
        changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
        group_starts = torch.cat((sorted_eids.new_zeros(1), changes))
        group_ends = torch.cat(
            (changes, torch.tensor([sorted_eids.numel()], device=device))
        )
        group_eids = sorted_eids.index_select(0, group_starts)
        starts_cpu = group_starts.tolist()
        ends_cpu = group_ends.tolist()
        groups_per_chunk = max(
            1,
            int(os.environ.get("MESH_EVOLVED_SURROGATE_GROUP_CHUNK", "256")),
        )
        sorted_outputs: list[torch.Tensor] = []
        grad_context = contextlib.nullcontext() if enable_input_grad else torch.no_grad()
        with grad_context:
            for group_start in range(0, group_starts.numel(), groups_per_chunk):
                group_end = min(group_start + groups_per_chunk, group_starts.numel())
                assignment_start = starts_cpu[group_start]
                assignment_end = ends_cpu[group_end - 1]
                n_groups = group_end - group_start
                local_starts = group_starts[group_start:group_end] - assignment_start
                local_ends = group_ends[group_start:group_end] - assignment_start
                group_sizes = local_ends - local_starts
                max_group = int(group_sizes.max())
                n_assignments = assignment_end - assignment_start
                group_index = torch.zeros(n_assignments, dtype=torch.long, device=device)
                if n_groups > 1:
                    group_index[local_starts[1:]] = 1
                group_index = group_index.cumsum(0)
                within_group = (
                    torch.arange(n_assignments, device=device)
                    - local_starts.index_select(0, group_index)
                )
                tids = sorted_tids[assignment_start:assignment_end]
                padded_x = torch.zeros(
                    n_groups,
                    max_group,
                    d_model,
                    dtype=expert_input.dtype,
                    device=device,
                )
                padded_x[group_index, within_group] = expert_input.index_select(0, tids)
                eids = group_eids[group_start:group_end]
                down = surr_W_down_cache.index_select(0, eids)
                hidden = torch.bmm(padded_x, down)
                hidden = torch.relu(hidden).square()
                up = surr_W_up_cache.index_select(0, eids)
                padded_output = torch.bmm(hidden, up)
                if surr_gain_cache is not None:
                    gain = surr_gain_cache.index_select(0, eids)
                    padded_output = padded_output * gain.unsqueeze(1)
                if surr_offset_cache is not None:
                    offset = surr_offset_cache.index_select(0, eids)
                    padded_output = padded_output + offset.unsqueeze(1)
                sorted_outputs.append(padded_output[group_index, within_group])
        output_sorted = torch.cat(sorted_outputs, dim=0)
        return torch.zeros_like(output_sorted).index_copy(0, sort_index, output_sorted)

    def _owned_assignment_outputs(
        self,
        expert_input: torch.Tensor,
        flat_eids: torch.Tensor,
        flat_tids: torch.Tensor,
        owned_pos: torch.Tensor,
        *,
        input_grad_scale: float,
    ) -> torch.Tensor:
        """Evaluate authoritative owned experts without combining assignments."""

        if owned_pos.numel() == 0:
            return expert_input.new_empty((0, expert_input.shape[-1]))
        owned_eids = flat_eids.index_select(0, owned_pos)
        owned_tids = flat_tids.index_select(0, owned_pos)
        scaled_input = scale_input_gradient(expert_input, input_grad_scale)
        selected_x = scaled_input.index_select(0, owned_tids)
        offload_state = getattr(self, "_offload_state", None)
        if offload_state is not None:
            from mesh.model.moe_offload import offloaded_assignments_forward

            assignment_ids = torch.arange(
                owned_pos.numel(), device=expert_input.device, dtype=torch.long
            )
            unit_weights = torch.ones(
                owned_pos.numel(), device=expert_input.device, dtype=expert_input.dtype
            )
            return offloaded_assignments_forward(
                offload_state,
                selected_x,
                owned_eids,
                assignment_ids,
                unit_weights,
                assume_all_local=True,
            )

        output = torch.zeros_like(selected_x)
        if os.environ.get("MESH_TRAINABLE_OWNED_EXPERT_GROUPED", "0") == "1":
            from mesh.model.moe_grouped import grouped_bmm_moe_forward
            from mesh.model.ternary_expert import TernaryExpertMLP

            owned_ids = sorted(
                self._owned_experts or set(range(self.n_routed_experts))
            )
            owned_experts = [self.experts[expert_id] for expert_id in owned_ids]
            if all(expert is not None for expert in owned_experts) and not any(
                hasattr(expert, "gate_proj")
                or not hasattr(expert, "up_proj")
                or not hasattr(expert, "down_proj")
                for expert in owned_experts
            ):
                if self._global_to_local is None:
                    global_to_local = torch.full(
                        (self.n_routed_experts,),
                        -1,
                        dtype=torch.long,
                        device=expert_input.device,
                    )
                    global_to_local[
                        torch.tensor(
                            owned_ids,
                            dtype=torch.long,
                            device=expert_input.device,
                        )
                    ] = torch.arange(
                        len(owned_ids),
                        dtype=torch.long,
                        device=expert_input.device,
                    )
                    self._global_to_local = global_to_local
                local_eids = self._global_to_local.index_select(0, owned_eids)
                ternary = isinstance(owned_experts[0], TernaryExpertMLP)
                if any(
                    isinstance(expert, TernaryExpertMLP) != ternary
                    for expert in owned_experts
                ):
                    raise RuntimeError("owned grouped dispatch has mixed expert types")
                unit_weights = torch.ones(
                    owned_pos.numel(),
                    1,
                    dtype=selected_x.dtype,
                    device=selected_x.device,
                )
                return grouped_bmm_moe_forward(
                    selected_x,
                    local_eids.reshape(-1, 1),
                    unit_weights,
                    owned_experts,
                    len(owned_ids),
                    ternary=ternary,
                    chunk_size=max(
                        1,
                        int(
                            os.environ.get(
                                "MESH_TRAINABLE_OWNED_EXPERT_GROUPED_CHUNK", "8"
                            )
                        ),
                    ),
                )
        for expert_id in sorted(self._owned_experts or set(range(self.n_routed_experts))):
            positions = (owned_eids == int(expert_id)).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            expert_output = self._run_expert(
                int(expert_id), selected_x.index_select(0, positions)
            )
            output = output.index_copy(0, positions, expert_output)
        return output

    def _surrogate_weighted_output(
        self,
        expert_input: torch.Tensor,
        flat_eids: torch.Tensor,
        flat_tids: torch.Tensor,
        flat_weights: torch.Tensor,
        positions: torch.Tensor,
        *,
        enable_input_grad: bool,
        input_vjp_coefficients: torch.Tensor | None = None,
        down_cache: torch.Tensor | None = None,
        up_cache: torch.Tensor | None = None,
        use_published_affine: bool = True,
    ) -> torch.Tensor:
        """Grouped published-surrogate dispatch for an assignment subset."""

        if positions.numel() == 0:
            return torch.zeros_like(expert_input)
        eids = flat_eids.index_select(0, positions)
        tids = flat_tids.index_select(0, positions)
        route_weights = flat_weights.index_select(0, positions)
        input_coefficients = (
            None
            if input_vjp_coefficients is None
            else input_vjp_coefficients.index_select(0, positions)
        )
        if down_cache is None or up_cache is None:
            (
                down_cache,
                up_cache,
                published_gain_cache,
                published_offset_cache,
            ) = self._surrogate_weight_cache_snapshot(expert_input.device)
        elif use_published_affine:
            (
                _published_down_cache,
                _published_up_cache,
                published_gain_cache,
                published_offset_cache,
            ) = self._surrogate_weight_cache_snapshot(expert_input.device)
        else:
            published_gain_cache = None
            published_offset_cache = None
        gain_cache = published_gain_cache if use_published_affine else None
        offset_cache = published_offset_cache if use_published_affine else None

        mode = os.environ.get("MESH_SURROGATE_FORWARD_MODE", "triton").lower()
        fused_input_vjp = (
            os.environ.get("MESH_TRITON_SURROGATE_INPUT_VJP", "1") != "0"
        )
        if (
            mode == "triton"
            and (not enable_input_grad or fused_input_vjp)
        ):
            kernel_input_coefficients = None
            if enable_input_grad:
                kernel_input_coefficients = (
                    torch.ones_like(route_weights)
                    if input_coefficients is None
                    else input_coefficients
                )
            try:
                from mesh.model.triton_surrogate import surrogate_forward

                output = surrogate_forward(
                    expert_input,
                    eids,
                    tids,
                    route_weights,
                    down_cache,
                    up_cache,
                    offset=offset_cache,
                    input_vjp_coefficients=kernel_input_coefficients,
                    output_dtype=expert_input.dtype,
                )
            except Exception:
                logger.exception(
                    "[moe] Triton evolved-surrogate path failed; falling back to grouped"
                )
                output = None
            if output is not None:
                return output

        device = expert_input.device
        d_model = int(expert_input.shape[-1])
        sort_index = eids.argsort(stable=True)
        sorted_eids = eids.index_select(0, sort_index)
        sorted_tids = tids.index_select(0, sort_index)
        sorted_weights = route_weights.index_select(0, sort_index)
        sorted_input_coefficients = (
            None
            if input_coefficients is None
            else input_coefficients.index_select(0, sort_index)
        )
        changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
        group_starts = torch.cat((sorted_eids.new_zeros(1), changes))
        group_ends = torch.cat(
            (changes, torch.tensor([sorted_eids.numel()], device=device))
        )
        group_eids = sorted_eids.index_select(0, group_starts)
        starts_cpu = group_starts.tolist()
        ends_cpu = group_ends.tolist()
        groups_per_chunk = max(
            1,
            int(os.environ.get("MESH_EVOLVED_SURROGATE_GROUP_CHUNK", "256")),
        )
        routed_output = torch.zeros_like(expert_input)
        for group_start in range(0, group_starts.numel(), groups_per_chunk):
            group_end = min(group_start + groups_per_chunk, group_starts.numel())
            assignment_start = starts_cpu[group_start]
            assignment_end = ends_cpu[group_end - 1]
            n_groups = group_end - group_start
            local_starts = group_starts[group_start:group_end] - assignment_start
            local_ends = group_ends[group_start:group_end] - assignment_start
            group_sizes = local_ends - local_starts
            max_group = int(group_sizes.max())
            n_assignments = assignment_end - assignment_start
            group_index = torch.zeros(n_assignments, dtype=torch.long, device=device)
            if n_groups > 1:
                group_index[local_starts[1:]] = 1
            group_index = group_index.cumsum(0)
            within_group = (
                torch.arange(n_assignments, device=device)
                - local_starts.index_select(0, group_index)
            )
            chunk_tids = sorted_tids[assignment_start:assignment_end]
            grad_context = (
                contextlib.nullcontext() if enable_input_grad else torch.no_grad()
            )
            with grad_context:
                padded_x = torch.zeros(
                    n_groups,
                    max_group,
                    d_model,
                    dtype=expert_input.dtype,
                    device=device,
                )
                padded_x[group_index, within_group] = expert_input.index_select(
                    0, chunk_tids
                )
                chunk_eids = group_eids[group_start:group_end]
                down = down_cache.index_select(0, chunk_eids)
                hidden = torch.relu(torch.bmm(padded_x, down)).square()
                up = up_cache.index_select(0, chunk_eids)
                padded_output = torch.bmm(hidden, up)
                if gain_cache is not None:
                    gain = gain_cache.index_select(0, chunk_eids)
                    padded_output = padded_output * gain.unsqueeze(1)
                if offset_cache is not None:
                    offset = offset_cache.index_select(0, chunk_eids)
                    padded_output = padded_output + offset.unsqueeze(1)
                assignment_output = padded_output[group_index, within_group]
            chunk_weights = sorted_weights[
                assignment_start:assignment_end
            ].unsqueeze(1).to(assignment_output.dtype)
            if sorted_input_coefficients is None:
                weighted = assignment_output * chunk_weights
            else:
                chunk_coefficients = sorted_input_coefficients[
                    assignment_start:assignment_end
                ].unsqueeze(1).to(assignment_output.dtype)
                value_path = assignment_output.detach() * chunk_weights
                input_path = (
                    assignment_output
                    * chunk_weights.detach()
                    * chunk_coefficients
                )
                weighted = value_path + input_path - input_path.detach()
            # Router weights and VJP coefficients may remain fp32 under
            # autocast.  The routed activation contract follows expert_input;
            # index_add requires its source to use that exact dtype.
            weighted = weighted.to(dtype=routed_output.dtype)
            routed_output = routed_output.index_add(0, chunk_tids, weighted)
        return routed_output

    def _forward_with_evolved_surrogates(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Dual-control Parallax forward from ``PARALLAX_EVOLUTION.md``."""

        from mesh.model.parallax_evolution import (
            input_vjp_coefficients,
            owned_input_vjp_scale,
            owner_residual_router_correction,
        )

        device = expert_input.device
        n_tokens, top_k = indices.shape
        if self._is_owned_lut is None:
            self._build_owned_lut(device)
        flat_eids = indices.reshape(-1)
        flat_tids = (
            torch.arange(n_tokens, device=device)
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )
        owner_flat = self._is_owned_lut.index_select(0, flat_eids)
        owner_mask = owner_flat.reshape(n_tokens, top_k)
        owned_pos = owner_flat.nonzero(as_tuple=True)[0]
        remote_pos = (~owner_flat).nonzero(as_tuple=True)[0]

        mode = self._expert_input_vjp_mode
        rho_x = self._expert_input_vjp_rho
        inverse_scale = self._inverse_owner_scale
        real_coeff, surrogate_coeff = input_vjp_coefficients(
            owner_flat,
            mode=mode,
            rho_x=rho_x,
            inverse_owner_scale=inverse_scale,
            owned_scale=self._owned_input_grad_scale,
        )
        real_input_scale = owned_input_vjp_scale(
            mode=mode,
            rho_x=rho_x,
            inverse_owner_scale=inverse_scale,
            owned_scale=self._owned_input_grad_scale,
        )

        flat_weights = weights.reshape(-1)
        real_owned = self._owned_assignment_outputs(
            expert_input,
            flat_eids,
            flat_tids,
            owned_pos,
            input_grad_scale=real_input_scale,
        )

        rho_s = self._router_score_cv_rho
        if rho_s is None:
            rho_s = 1.0 / float(inverse_scale)
        correction_scale = float(rho_s) * float(inverse_scale) - 1.0
        needs_router_correction = not math.isclose(
            correction_scale, 0.0, rel_tol=0.0, abs_tol=1e-12
        )
        audit_cap = max(
            0, int(os.environ.get("MESH_EVOLVED_OWNER_AUDIT_ASSIGNMENTS", "0"))
        )
        audit_pos = owned_pos
        audit_real = real_owned.detach()
        if not needs_router_correction and audit_cap > 0 and owned_pos.numel() > audit_cap:
            stride = (owned_pos.numel() + audit_cap - 1) // audit_cap
            audit_local = torch.arange(
                0, owned_pos.numel(), stride, device=device
            )[:audit_cap]
            audit_pos = owned_pos.index_select(0, audit_local)
            audit_real = audit_real.index_select(0, audit_local)
        evaluate_owned_surrogate = needs_router_correction or audit_cap > 0
        if evaluate_owned_surrogate:
            published_owned = self._surrogate_assignment_outputs(
                expert_input,
                flat_eids.index_select(0, audit_pos),
                flat_tids.index_select(0, audit_pos),
                enable_input_grad=False,
            )
            owner_residual_values = audit_real - published_owned.detach()
        else:
            owner_residual_values = expert_input.new_empty(
                (0, expert_input.shape[-1])
            )

        remote_surrogate_input_vjp = mode in {
            "mixed_vjp",
            "full_control_variate",
        }
        routed_out = self._surrogate_weighted_output(
            expert_input,
            flat_eids,
            flat_tids,
            flat_weights,
            remote_pos,
            enable_input_grad=remote_surrogate_input_vjp,
            input_vjp_coefficients=surrogate_coeff,
        )
        if owned_pos.numel() > 0:
            owned_weighted = real_owned * flat_weights.index_select(
                0, owned_pos
            ).unsqueeze(1)
            owned_weighted = owned_weighted.to(dtype=routed_out.dtype)
            routed_out = routed_out.index_add(
                0,
                flat_tids.index_select(0, owned_pos),
                owned_weighted,
            )
        owner_surrogate_input_vjp = mode == "full_control_variate" and not math.isclose(
            1.0 - float(rho_x) * float(inverse_scale),
            0.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        if owner_surrogate_input_vjp:
            surrogate_vjp = self._surrogate_weighted_output(
                expert_input,
                flat_eids,
                flat_tids,
                flat_weights.detach() * surrogate_coeff.to(flat_weights.dtype),
                owned_pos,
                enable_input_grad=True,
            )
            routed_out = routed_out + surrogate_vjp - surrogate_vjp.detach()

        if needs_router_correction:
            routed_out = routed_out + owner_residual_router_correction(
                weights,
                owner_residual_values,
                owned_pos,
                rho_s=float(rho_s),
                inverse_owner_scale=float(inverse_scale),
            )

        with torch.no_grad():
            if owner_residual_values.numel() > 0:
                residual = owner_residual_values.float()
                real = audit_real.float()
                owner_gate_mass = (
                    weights.detach().float() * owner_mask.float()
                ).sum(dim=-1).mean()
                residual_mean = residual.mean(dim=0)
                self._last_evolved_surrogate_stats = {
                    "owner_forward_mse": residual.square().mean(),
                    "owner_forward_relative_mse": residual.square().mean()
                    / real.square().mean().clamp_min(1e-12),
                    "owner_residual_mean_norm": residual_mean.norm(),
                    "owner_residual_rms": residual.square().mean().sqrt(),
                    "owner_assignment_fraction": owner_flat.float().mean(),
                    "owner_gate_mass": owner_gate_mass,
                    "input_exact_gate_mass": (
                        weights.detach().float().reshape(-1) * real_coeff.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_gate_mass": (
                        weights.detach().float().reshape(-1)
                        * surrogate_coeff.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_abs_gate_mass": (
                        weights.detach().float().reshape(-1)
                        * surrogate_coeff.float().abs()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "router_rho_s": torch.tensor(float(rho_s), device=device),
                    "input_rho_x": torch.tensor(float(rho_x), device=device),
                    "owner_audit_assignments": torch.tensor(
                        float(audit_pos.numel()), device=device
                    ),
                }
            else:
                self._last_evolved_surrogate_stats = {
                    "owner_assignment_fraction": owner_flat.float().mean(),
                    "owner_gate_mass": (
                        weights.detach().float() * owner_mask.float()
                    ).sum(dim=-1).mean(),
                    "input_exact_gate_mass": (
                        weights.detach().float().reshape(-1) * real_coeff.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_gate_mass": (
                        weights.detach().float().reshape(-1)
                        * surrogate_coeff.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_abs_gate_mass": (
                        weights.detach().float().reshape(-1)
                        * surrogate_coeff.float().abs()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "router_rho_s": torch.tensor(float(rho_s), device=device),
                    "input_rho_x": torch.tensor(float(rho_x), device=device),
                    "owner_audit_assignments": torch.tensor(0.0, device=device),
                }
        return routed_out

    def _forward_with_fragment_surrogates(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Run one exact local hidden fragment plus detached remote fragments."""

        if self._expert_fragment_channels is None:
            raise RuntimeError("fragmented execution has no local channel partition")
        if self._fragment_remote_down_cache is None or self._fragment_remote_up_cache is None:
            raise RuntimeError("fragmented execution has no published remote surrogate bank")
        resident = [expert for expert in self.experts if expert is not None]
        from mesh.model.moe_grouped import grouped_bmm_moe_fragment_forward
        from mesh.model.ternary_expert import TernaryExpertMLP

        ternary = isinstance(resident[0], TernaryExpertMLP)
        blend = float(self._expert_fragment_forward_blend)
        local_route_weights = weights
        if blend < 1.0:
            # The local real value is blended below, but its parameter and
            # input derivatives remain full strength. Scale only the router's
            # derivative through this dispatch without changing its value.
            local_route_weights = weights.detach() + blend * (
                weights - weights.detach()
            )
        local_output = grouped_bmm_moe_fragment_forward(
            expert_input,
            indices,
            local_route_weights,
            self.experts,
            self.n_routed_experts,
            self._expert_fragment_channels,
            ternary=ternary,
            chunk_size=max(
                1,
                int(os.environ.get("MESH_TRAINABLE_EXPERT_GROUPED_CHUNK", "8")),
            ),
        )
        n_tokens, top_k = indices.shape
        flat_eids = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_tids = (
            torch.arange(n_tokens, device=expert_input.device)
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )
        positions = torch.arange(flat_eids.numel(), device=expert_input.device)
        remote_output = self._surrogate_weighted_output(
            expert_input,
            flat_eids,
            flat_tids,
            flat_weights,
            positions,
            enable_input_grad=False,
            down_cache=self._fragment_remote_down_cache,
            up_cache=self._fragment_remote_up_cache,
            use_published_affine=False,
        )
        routed_output = remote_output + local_output
        if blend < 1.0:
            local_surrogate = self._surrogate_weighted_output(
                expert_input,
                flat_eids,
                flat_tids,
                flat_weights,
                positions,
                enable_input_grad=False,
                down_cache=self._fragment_surr_down_bank[self._expert_fragment_id],
                up_cache=self._fragment_surr_up_bank[self._expert_fragment_id],
                use_published_affine=False,
            )
            residual_weight = 1.0 - blend
            local_blended = (
                blend * local_output
                + residual_weight * (local_output - local_output.detach())
            )
            routed_output = (
                remote_output
                + local_blended
                + residual_weight * local_surrogate
            )
        self._last_evolved_surrogate_stats = {
            "fragment_count": torch.tensor(
                float(self._expert_fragment_count), device=expert_input.device
            ),
            "fragment_exact_fraction": torch.tensor(
                1.0 / float(self._expert_fragment_count), device=expert_input.device
            ),
            "fragment_surrogate_rank": torch.tensor(
                float(self._expert_fragment_surrogate_rank), device=expert_input.device
            ),
            "fragment_remote_rank": torch.tensor(
                float(self._fragment_remote_down_cache.shape[-1]),
                device=expert_input.device,
            ),
            "fragment_forward_blend": torch.tensor(
                blend,
                device=expert_input.device,
            ),
        }
        return routed_output

    def _forward_with_mixed_exact_surrogates(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Run the configured packed-LTE cohort and a detached surrogate tail."""

        offload_state = getattr(self, "_offload_state", None)
        if offload_state is None or getattr(offload_state, "federated_relora", None) is None:
            raise RuntimeError(
                "mixed exact execution requires a federated ReLoRA offload runtime"
            )
        if self._mixed_exact_experts is None:
            raise RuntimeError("mixed exact execution has no cohort")
        if self._mixed_exact_lut is None or self._mixed_exact_lut.device != expert_input.device:
            self._build_mixed_exact_lut(expert_input.device)
        assert self._mixed_exact_lut is not None

        n_tokens, top_k = indices.shape
        flat_eids = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_tids = (
            torch.arange(n_tokens, device=expert_input.device)
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )
        exact_mask = self._mixed_exact_lut.index_select(0, flat_eids)
        exact_pos = exact_mask.nonzero(as_tuple=True)[0]
        tail_pos = (~exact_mask).nonzero(as_tuple=True)[0]

        routed_out = self._surrogate_weighted_output(
            expert_input,
            flat_eids,
            flat_tids,
            flat_weights,
            tail_pos,
            enable_input_grad=False,
        )
        if exact_pos.numel() > 0:
            from mesh.model.moe_offload import offloaded_assignments_forward

            exact_input = (
                expert_input
                if self._mixed_exact_attach_input_vjp
                else expert_input.detach()
            )
            exact_out = offloaded_assignments_forward(
                offload_state,
                exact_input,
                flat_eids.index_select(0, exact_pos),
                flat_tids.index_select(0, exact_pos),
                flat_weights.index_select(0, exact_pos),
                assume_all_local=True,
            )
            routed_out = routed_out + exact_out.to(routed_out.dtype)

        with torch.no_grad():
            flat_gate = flat_weights.detach().float()
            exact_gate_mass = flat_gate[exact_mask].sum()
            total_gate_mass = flat_gate.sum().clamp_min(1e-12)
            self._last_evolved_surrogate_stats = {
                "mixed_exact_assignment_fraction": exact_mask.float().mean(),
                "mixed_exact_gate_mass_fraction": exact_gate_mass / total_gate_mass,
                "mixed_exact_input_vjp_attached": torch.tensor(
                    float(self._mixed_exact_attach_input_vjp),
                    device=expert_input.device,
                ),
                "mixed_exact_cohort_experts": torch.tensor(
                    float(len(self._mixed_exact_experts)),
                    device=expert_input.device,
                ),
            }
        return routed_out

    def _forward_with_surrogates(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Ownership-aware routed expert forward with minimized CPU-GPU sync.

        Owned path: single .cpu() transfer for boundaries, then sequential expert
        dispatch (32 experts per layer). Eliminates ~1500 .item() syncs per microbatch.
        Surrogates: cached weight tensors + vectorized bmm (zero .tolist() calls).
        """
        device = expert_input.device
        n_tokens, d = expert_input.shape
        top_k = indices.shape[1]

        # Lazy-build caches
        if self._is_owned_lut is None:
            self._build_owned_lut(device)
        (
            surr_W_down_cache,
            surr_W_up_cache,
            _surr_gain_cache,
            surr_offset_cache,
        ) = self._surrogate_weight_cache_snapshot(device)

        # Flatten all (token, expert, weight) assignments
        flat_eids = indices.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_tids = (
            torch.arange(
                n_tokens,
                device=device,
            )
            .unsqueeze(1)
            .expand(-1, top_k)
            .reshape(-1)
        )

        # Split into owned vs surrogate via LUT
        owned_mask = self._is_owned_lut[flat_eids]
        routed_out = torch.zeros_like(expert_input)

        # === OWNED PATH (all-at-once bmm — single vectorized dispatch for all owned experts) ===
        owned_pos = owned_mask.nonzero(as_tuple=True)[0]
        owned_expert_input = scale_input_gradient(
            expert_input,
            self._owned_input_grad_scale,
        )
        _offload_state = getattr(self, "_offload_state", None)
        if owned_pos.numel() > 0 and _offload_state is not None:
            # MESH_EXPERT_OFFLOAD: owned experts live as int8+alpha GPU stacks;
            # dispatch through the offloaded autograd fn (routing-weight grads
            # flow to the router, expert wgrads go to the CPU window
            # accumulators via the offload sink).  The surrogate path below is
            # untouched.
            from mesh.model.moe_offload import offloaded_assignments_forward

            # owned_pos already filters to the local stack set (the owned LUT
            # and the offload install use the same ownership) — skip the
            # membership check, which is a per-dispatch host sync on CUDA.
            routed_out = routed_out + offloaded_assignments_forward(
                _offload_state,
                owned_expert_input,
                flat_eids[owned_pos],
                flat_tids[owned_pos],
                flat_weights[owned_pos],
                assume_all_local=True,
            )
        elif owned_pos.numel() > 0:
            owned_eids = flat_eids[owned_pos]
            owned_tids = flat_tids[owned_pos]
            owned_wts = flat_weights[owned_pos]

            sort_idx = owned_eids.argsort(stable=True)
            sorted_eids = owned_eids[sort_idx]
            sorted_tids = owned_tids[sort_idx]
            sorted_wts = owned_wts[sort_idx]

            changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
            g_starts = torch.cat([sorted_eids.new_zeros(1), changes])
            g_ends = torch.cat([changes, torch.tensor([len(sorted_eids)], device=device)])
            n_groups = g_starts.shape[0]
            g_eids = sorted_eids[g_starts]

            # Build global→local mapping if needed
            if self._global_to_local is None:
                owned_list = (
                    sorted(self._owned_experts)
                    if self._owned_experts is not None
                    else list(range(self.n_routed_experts))
                )
                n_owned = len(owned_list)
                g2l = torch.full((self.n_routed_experts,), -1, dtype=torch.long, device=device)
                g2l[torch.tensor(owned_list, dtype=torch.long, device=device)] = torch.arange(
                    n_owned, dtype=torch.long, device=device
                )
                self._global_to_local = g2l

            # === DeepGEMM FP8 grouped GEMM path (SM90+) ===
            # Replaces per-expert chunked BMM with a few large grouped GEMM kernels.
            # Builds owned-only FP8 cache (~2.7GB transient), freed after backward.
            _use_dg_owned = getattr(self, "use_deepgemm", False) and HAS_DEEPGEMM
            if _use_dg_owned:
                # Get/build owned-only FP8 cache
                _evt_cache = self._dg_record_start("cache_wait")
                cache = getattr(self, "_deepgemm_cache", None)
                if cache is None:
                    cache = DeepGEMMExpertCache()
                    self._deepgemm_cache = cache
                # Non-blocking swap if async rebuild completed
                cache.swap_if_ready(
                    release_pending=os.environ.get("MESH_DEEPGEMM_ROLLING_CACHE", "0").lower()
                    in ("1", "true", "yes", "on")
                )
                if not cache.valid:
                    # Synchronous fallback (first step or no pipeline)
                    owned_mask_list = [False] * self.n_routed_experts
                    for eid in self._owned_experts or range(self.n_routed_experts):
                        owned_mask_list[eid] = True
                    cache.update(
                        self.experts,
                        self.n_routed_experts,
                        owned_mask=owned_mask_list,
                    )
                self._dg_record_end("cache_wait", _evt_cache)

                # Lazy-allocate D2H staging buffers (same as lazy-dequant path)
                skip_owned_dw = os.getenv("MESH_DEEPGEMM_SKIP_OWNED_DW", "0").lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                if (
                    self._d2h_stream is not None
                    and not skip_owned_dw
                    and self._d2h_staging_up is None
                ):
                    n_owned_local = (
                        len(sorted(self._owned_experts))
                        if self._owned_experts
                        else self.n_routed_experts
                    )
                    e0 = None
                    for eid in (
                        sorted(self._owned_experts)
                        if self._owned_experts
                        else range(self.n_routed_experts)
                    ):
                        if self.experts[eid] is not None:
                            e0 = self.experts[eid]
                            break
                    if e0 is not None:
                        d_in = e0.up_proj.in_features
                        hidden = e0.up_proj.out_features
                        self._d2h_staging_up = torch.zeros(
                            n_owned_local,
                            d_in,
                            hidden,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        self._d2h_staging_down = torch.zeros(
                            n_owned_local,
                            hidden,
                            d_in,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        self._owned_expert_ids = (
                            sorted(self._owned_experts)
                            if self._owned_experts
                            else list(range(self.n_routed_experts))
                        )

                _evt_owned = self._dg_record_start("owned_deepgemm")
                owned_out = deepgemm_owned_forward(
                    owned_expert_input,
                    owned_eids,
                    owned_tids,
                    owned_wts,
                    cache,
                    None if skip_owned_dw else self._d2h_staging_up,
                    None if skip_owned_dw else self._d2h_staging_down,
                    self._d2h_stream,
                    self._d2h_event,
                    self._d2h_staging_dirty,
                    getattr(self, "_owned_expert_ids", None),
                )
                routed_out += owned_out
                self._dg_record_end("owned_deepgemm", _evt_owned)

            if not _use_dg_owned:
                # Lazy-dequant path: pass packed uint8 to autograd, re-dequantize on backward.
                # Saves ~468MB/layer (16.8GB across 36 MoE layers) at ~0.1% compute cost.
                use_lazy = (
                    self._use_lazy_dequant
                    and torch.is_grad_enabled()
                    and self._force_owned_cache_rebuild
                )
                if use_lazy:
                    self._build_packed_stacks(device)

                if use_lazy and self._packed_up_stack is not None:
                    n_owned = (
                        len(sorted(self._owned_experts))
                        if self._owned_experts is not None
                        else self.n_routed_experts
                    )

                    # Lazy-allocate D2H staging buffers
                    if self._d2h_stream is not None and self._d2h_staging_up is None:
                        e0 = None
                        for eid in (
                            sorted(self._owned_experts)
                            if self._owned_experts
                            else range(self.n_routed_experts)
                        ):
                            if self.experts[eid] is not None:
                                e0 = self.experts[eid]
                                break
                        if e0 is not None:
                            d_in = e0.up_proj.in_features
                            hidden = e0.up_proj.out_features
                            self._d2h_staging_up = torch.zeros(
                                n_owned,
                                d_in,
                                hidden,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            self._d2h_staging_down = torch.zeros(
                                n_owned,
                                hidden,
                                d_in,
                                dtype=torch.bfloat16,
                                device=device,
                            )
                            self._owned_expert_ids = (
                                sorted(self._owned_experts)
                                if self._owned_experts
                                else list(range(self.n_routed_experts))
                            )

                    # Chunk owned groups to bound peak memory.
                    # Pre-transfer group boundaries to CPU to avoid per-chunk .item() syncs.
                    _g_starts_cpu = g_starts.tolist()
                    _g_ends_cpu = g_ends.tolist()
                    _OWNED_CHUNK = 32
                    for c_start in range(0, n_groups, _OWNED_CHUNK):
                        c_end = min(c_start + _OWNED_CHUNK, n_groups)
                        a_start = _g_starts_cpu[c_start]
                        a_end = _g_ends_cpu[c_end - 1]
                        c_n = c_end - c_start

                        c_tids = sorted_tids[a_start:a_end]
                        c_wts = sorted_wts[a_start:a_end]
                        c_g_eids = g_eids[c_start:c_end]

                        c_g_starts = g_starts[c_start:c_end] - a_start
                        c_g_ends = g_ends[c_start:c_end] - a_start
                        c_sizes = c_g_ends - c_g_starts
                        c_max_g = int(c_sizes.max())

                        c_len = a_end - a_start
                        c_group_idx = torch.zeros(c_len, dtype=torch.long, device=device)
                        if c_n > 1:
                            c_group_idx[c_g_starts[1:]] = 1
                        c_group_idx = c_group_idx.cumsum(0)
                        c_within_pos = torch.arange(c_len, device=device) - c_g_starts[c_group_idx]

                        local_eids = self._global_to_local[c_g_eids]

                        owned_out = _LazyDequantOwnedBMM.apply(
                            owned_expert_input,
                            c_tids,
                            c_wts,
                            c_g_eids,
                            c_group_idx,
                            c_within_pos,
                            c_n,
                            c_max_g,
                            self._packed_up_stack,
                            self._alpha_up_stack,
                            self._packed_down_stack,
                            self._alpha_down_stack,
                            local_eids,
                            self._packed_out_features_up,
                            self._packed_in_features_up,
                            self._packed_out_features_down,
                            self._packed_in_features_down,
                            self._d2h_staging_up,
                            self._d2h_staging_down,
                            self._d2h_stream,
                            self._d2h_event,
                            self._d2h_staging_dirty,
                            n_owned,
                        )
                        routed_out += owned_out
                else:
                    # Legacy path: pre-dequantized bf16 weight cache + _BatchOwnedSTE
                    self._ensure_owned_weight_cache(device)

                    # Pre-transfer group boundaries to CPU (legacy path)
                    _g_starts_cpu = g_starts.tolist()
                    _g_ends_cpu = g_ends.tolist()
                    _OWNED_CHUNK = 32
                    for c_start in range(0, n_groups, _OWNED_CHUNK):
                        c_end = min(c_start + _OWNED_CHUNK, n_groups)
                        a_start = _g_starts_cpu[c_start]
                        a_end = _g_ends_cpu[c_end - 1]
                        c_n = c_end - c_start

                        c_tids = sorted_tids[a_start:a_end]
                        c_wts = sorted_wts[a_start:a_end]
                        c_g_starts = g_starts[c_start:c_end] - a_start
                        c_g_ends = g_ends[c_start:c_end] - a_start
                        c_g_eids = g_eids[c_start:c_end]
                        c_sizes = c_g_ends - c_g_starts
                        c_max_g = int(c_sizes.max())

                        c_len = a_end - a_start
                        c_group_idx = torch.zeros(c_len, dtype=torch.long, device=device)
                        if c_n > 1:
                            c_group_idx[c_g_starts[1:]] = 1
                        c_group_idx = c_group_idx.cumsum(0)
                        c_within_pos = torch.arange(c_len, device=device) - c_g_starts[c_group_idx]

                        local_eids = self._global_to_local[c_g_eids]

                        owned_out = self._owned_bmm_core(
                            owned_expert_input,
                            self._owned_W_up_stacked,
                            self._owned_W_down_stacked,
                            c_tids,
                            c_wts,
                            local_eids,
                            c_group_idx,
                            c_within_pos,
                            c_n,
                            c_max_g,
                        )
                        routed_out += owned_out

                    # Free owned weight cache to avoid accumulation across 36 MoE layers.
                    if getattr(self, "_force_owned_cache_rebuild", False):
                        self._owned_W_up_stacked = None
                        self._owned_W_down_stacked = None

        # === SURROGATE PATH (frozen expert map, trainable routing weights) ===
        _evt_surr = self._dg_record_start("surrogate_dispatch")
        surr_pos = (~owned_mask).nonzero(as_tuple=True)[0]
        if surr_pos.numel() > 0:
            surr_eids = flat_eids[surr_pos]
            surr_tids = flat_tids[surr_pos]
            surr_wts = flat_weights[surr_pos]

            _surr_mode = os.environ.get("MESH_SURROGATE_FORWARD_MODE", "triton").lower()
            if _surr_mode == "triton" and self._detach_routed:
                try:
                    from mesh.model.triton_surrogate import (
                        surrogate_forward as _triton_surrogate_forward,
                    )

                    surr_out = _triton_surrogate_forward(
                        expert_input,
                        surr_eids,
                        surr_tids,
                        surr_wts,
                        surr_W_down_cache,
                        surr_W_up_cache,
                        offset=surr_offset_cache,
                        output_dtype=routed_out.dtype,
                    )
                except Exception:
                    logger.exception(
                        "[moe] Triton surrogate path failed; falling back to grouped"
                    )
                    surr_out = None
                if surr_out is not None:
                    routed_out = routed_out + surr_out
                    self._dg_record_end("surrogate_dispatch", _evt_surr)
                    return routed_out

            if _surr_mode == "assignment":
                chunk = max(
                    1,
                    int(os.environ.get("MESH_SURROGATE_ASSIGNMENT_CHUNK", "4096")),
                )
                for a_start in range(0, surr_eids.numel(), chunk):
                    a_end = min(a_start + chunk, surr_eids.numel())
                    c_eids = surr_eids[a_start:a_end]
                    c_tids = surr_tids[a_start:a_end]
                    c_wts = surr_wts[a_start:a_end]
                    grad_context = torch.no_grad() if self._detach_routed else contextlib.nullcontext()
                    with grad_context:
                        x_c = expert_input.index_select(0, c_tids)
                        W_down = surr_W_down_cache.index_select(0, c_eids)
                        h = torch.bmm(x_c.unsqueeze(1), W_down).squeeze(1)
                        h = torch.relu(h) ** 2
                        W_up = surr_W_up_cache.index_select(0, c_eids)
                        surr_out = torch.bmm(h.unsqueeze(1), W_up).squeeze(1)
                        if surr_offset_cache is not None:
                            surr_out = surr_out + surr_offset_cache.index_select(
                                0, c_eids
                            )
                    weighted_surr = surr_out * c_wts.unsqueeze(1).to(surr_out.dtype)
                    routed_out = routed_out.index_add(0, c_tids, weighted_surr)
                self._dg_record_end("surrogate_dispatch", _evt_surr)
                return routed_out

            surr_sort = surr_eids.argsort(stable=True)
            s_eids = surr_eids[surr_sort]
            s_tids = surr_tids[surr_sort]
            s_wts = surr_wts[surr_sort]

            changes = torch.where(s_eids[1:] != s_eids[:-1])[0] + 1
            g_starts = torch.cat([s_eids.new_zeros(1), changes])
            g_ends = torch.cat([changes, torch.tensor([s_eids.shape[0]], device=device)])
            n_groups = g_starts.shape[0]
            g_eids = s_eids[g_starts]

            # Chunk surrogate groups to bound peak memory.
            # Each chunk gets its own max_g, reducing padding waste.
            _SURR_CHUNK = 256  # groups per chunk
            # Pre-transfer group boundaries to CPU to avoid per-chunk .item() GPU→CPU syncs
            _sg_starts_cpu = g_starts.tolist()
            _sg_ends_cpu = g_ends.tolist()
            for c_start in range(0, n_groups, _SURR_CHUNK):
                c_end = min(c_start + _SURR_CHUNK, n_groups)
                # Assignment range for this chunk of groups
                a_start = _sg_starts_cpu[c_start]
                a_end = _sg_ends_cpu[c_end - 1]
                c_n = c_end - c_start

                c_tids = s_tids[a_start:a_end]
                c_wts = s_wts[a_start:a_end]
                c_g_starts = g_starts[c_start:c_end] - a_start
                c_g_ends = g_ends[c_start:c_end] - a_start
                c_g_eids = g_eids[c_start:c_end]
                c_sizes = c_g_ends - c_g_starts
                c_max_g = int(c_sizes.max())

                # Build chunk-local group index and within-group position
                c_len = a_end - a_start
                c_group_idx = torch.zeros(c_len, dtype=torch.long, device=device)
                if c_n > 1:
                    c_group_idx[c_g_starts[1:]] = 1
                c_group_idx = c_group_idx.cumsum(0)
                c_within_pos = torch.arange(c_len, device=device) - c_g_starts[c_group_idx]

                grad_context = torch.no_grad() if self._detach_routed else contextlib.nullcontext()
                with grad_context:
                    # Scatter inputs into padded tensor (chunk-sized)
                    padded_x = torch.zeros(c_n, c_max_g, d, dtype=expert_input.dtype, device=device)
                    padded_x[c_group_idx, c_within_pos] = expert_input[c_tids]

                    # Cached weight lookup
                    W_down = surr_W_down_cache[c_g_eids]  # (c_n, d, rank)
                    W_up = surr_W_up_cache[c_g_eids]  # (c_n, rank, d)

                    # Batched surrogate forward
                    h = torch.bmm(padded_x, W_down)
                    h = torch.relu(h) ** 2
                    padded_out = torch.bmm(h, W_up)
                    if surr_offset_cache is not None:
                        padded_out = padded_out + surr_offset_cache[
                            c_g_eids
                        ].unsqueeze(1)

                    # Gather active outputs, weight, and scatter into routed_out
                    surr_out = padded_out[c_group_idx, c_within_pos]
                weighted_surr = surr_out * c_wts.unsqueeze(1).to(surr_out.dtype)
                routed_out = routed_out.index_add(0, c_tids, weighted_surr)

        self._dg_record_end("surrogate_dispatch", _evt_surr)
        return routed_out

    def _forward_shared_with_surrogates(self, x_shared: torch.Tensor) -> torch.Tensor:
        """Ownership-aware shared expert forward."""
        shared_out = torch.zeros_like(x_shared)
        for si, se in enumerate(self.shared_experts):
            is_owned = self._owned_shared is None or si in self._owned_shared
            if is_owned:
                so = se(x_shared)
            else:
                if self._detach_shared:
                    with torch.no_grad():
                        so = self._shared_surrogates[si](x_shared)
                else:
                    so = self._shared_surrogates[si](x_shared)
            shared_out = shared_out + so
        if self.n_shared_experts > 1:
            shared_out = shared_out / self.n_shared_experts
        return shared_out

    # ── Calibration cache ────────────────────────────────────────────

    def append_calibration_sample(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        routed_output: torch.Tensor | None = None,
        *,
        router_input: torch.Tensor | None = None,
        full_logits: torch.Tensor | None = None,
    ):
        """Append a micro-batch of calibration data to the rolling CPU ring buffer.

        Called from _forward_impl during training. Uses non-blocking GPU→CPU copy.
        Thread-safe: background refit thread may read via get_calibration_data().
        Indices stored as int16 (supports up to 32K experts, 256 in practice).
        """
        if not self._cal_capture_enabled:
            return
        source_token_count = int(expert_input.shape[0])
        cap = int(os.environ.get("MESH_SURROGATE_CAL_TOKENS", "0") or 0)
        sample = None
        if cap > 0 and expert_input.shape[0] > cap:
            # Evenly cover the microbatch without RNG coupling between ranks.
            # At B4/4K, cap=4096 still leaves hundreds of routed samples per
            # expert per ring entry while cutting calibration PCIe traffic 4x.
            sample = (
                torch.arange(cap, device=expert_input.device, dtype=torch.long)
                * int(expert_input.shape[0])
                // cap
            )
            expert_input = expert_input.index_select(0, sample)
            indices = indices.index_select(0, sample)
            if weights is not None:
                weights = weights.index_select(0, sample)
            if selected_logits is not None:
                selected_logits = selected_logits.index_select(0, sample)
            if router_input is not None:
                router_input = router_input.index_select(0, sample)
            if full_logits is not None:
                full_logits = full_logits.index_select(0, sample)
        audit_rows = None
        audit_router_input = None
        audit_full_logits = None
        if (
            self._audit_capture_router_state
            and router_input is not None
            and full_logits is not None
        ):
            audit_count = min(self._audit_capture_tokens, int(expert_input.shape[0]))
            audit_rows = (
                torch.arange(
                    audit_count,
                    device=expert_input.device,
                    dtype=torch.long,
                )
                * int(expert_input.shape[0])
                // audit_count
            )
            audit_router_input = router_input.index_select(0, audit_rows)
            audit_full_logits = full_logits.index_select(0, audit_rows)
        # Synchronize to ensure tensors are computed before CPU copy
        latent_version = int(self._surrogate_latent_version)
        x_cpu = expert_input.detach().to("cpu", non_blocking=True)
        idx_cpu = indices.detach().to(dtype=torch.int16, device="cpu", non_blocking=True)
        forward_ready_event = None
        if expert_input.is_cuda:
            forward_ready_event = torch.cuda.Event()
            forward_ready_event.record(torch.cuda.current_stream(expert_input.device))
        record: dict[str, object] = {
            "x": x_cpu,
            "indices": idx_cpu,
            "source_token_count": source_token_count,
            "capture_token_count": int(expert_input.shape[0]),
            "latent_version": latent_version,
            "forward_ready_event": forward_ready_event,
            "weights": (
                None
                if weights is None
                else weights.detach().to("cpu", non_blocking=True)
            ),
            "selected_logits": (
                None
                if selected_logits is None
                else selected_logits.detach().to("cpu", non_blocking=True)
            ),
            "output_grad": None,
            "audit_rows": (
                None
                if audit_rows is None
                else audit_rows.detach().to("cpu", non_blocking=True)
            ),
            "router_input": (
                None
                if audit_router_input is None
                else audit_router_input.detach().to("cpu", non_blocking=True)
            ),
            "full_logits": (
                None
                if audit_full_logits is None
                else audit_full_logits.detach().to("cpu", non_blocking=True)
            ),
        }
        with self._cal_ring_lock:
            record["capture_sequence"] = self._cal_record_sequence
            self._cal_record_sequence += 1
            self._cal_ring_x.append(x_cpu)
            self._cal_ring_indices.append(idx_cpu)
            self._cal_ring_latent_versions.append(latent_version)
            self._cal_ring_records.append(record)
            while len(self._cal_ring_x) > self._cal_ring_max:
                self._cal_ring_x.popleft()
                self._cal_ring_indices.popleft()
                self._cal_ring_latent_versions.popleft()
                self._cal_ring_records.popleft()

        if (
            (
                self._surrogate_event_trigger
                or self._audit_capture_evidence
                or self._audit_capture_router_state
                or (
                    self._expert_gradient_bridge is not None
                    and self._expert_gradient_bridge.needs_calibration_output_grad
                )
                or (
                    self._expert_shadow_backflow is not None
                    and self._expert_shadow_backflow.needs_calibration_output_grad
                )
            )
            and routed_output is not None
            and routed_output.requires_grad
        ):

            def _capture_output_grad(grad: torch.Tensor) -> torch.Tensor:
                selected_grad = grad if sample is None else grad.index_select(0, sample)
                output_grad_cpu = selected_grad.detach().to("cpu", non_blocking=True)
                output_grad_ready_event = None
                if selected_grad.is_cuda:
                    output_grad_ready_event = torch.cuda.Event()
                    output_grad_ready_event.record(
                        torch.cuda.current_stream(selected_grad.device)
                    )
                # The reader snapshots records under the same lock, so it
                # cannot observe the host tensor without its readiness event.
                with self._cal_ring_lock:
                    record["output_grad"] = output_grad_cpu
                    record["output_grad_ready_event"] = output_grad_ready_event
                return grad

            routed_output.register_hook(_capture_output_grad)

    def get_calibration_data(
        self,
        device: torch.device | None = None,
        *,
        synchronize: bool = True,
    ):
        """Snapshot and concatenate the ring buffer for refit.

        Returns (expert_input, indices) concatenated from all buffered micro-batches.
        If device is provided, transfers the result to that device.
        Returns (None, None) if buffer is empty.
        Thread-safe: takes a snapshot under lock, then concatenates outside lock.
        """
        with self._cal_ring_lock:
            if not self._cal_ring_x:
                return None, None
            x_list = list(self._cal_ring_x)
            idx_list = list(self._cal_ring_indices)
            latent_versions = list(self._cal_ring_latent_versions)

        if len(latent_versions) == len(x_list):
            current_version = int(self._surrogate_latent_version)
            compatible = [
                index
                for index, latent_version in enumerate(latent_versions)
                if latent_version == current_version
            ]
            x_list = [x_list[index] for index in compatible]
            idx_list = [idx_list[index] for index in compatible]
            if not x_list:
                return None, None

        # CUDA sync: ensure all non-blocking copies have completed
        if synchronize and torch.cuda.is_available():
            torch.cuda.synchronize()

        x_cat = torch.cat(x_list, dim=0)
        idx_cat = torch.cat(idx_list, dim=0).to(torch.long)  # refit expects long indices
        if device is not None:
            x_cat = x_cat.to(device)
            idx_cat = idx_cat.to(device)
        return x_cat, idx_cat

    def get_calibration_samples_for_experts(
        self,
        expert_indices: list[int],
        *,
        max_tokens_per_expert: int,
        min_tokens_per_expert: int,
        temporal_order: bool = False,
    ) -> dict[int, torch.Tensor]:
        """Uniformly sample matching rows without concatenating the full ring.

        The previous refit path concatenated every activation and index entry
        before filtering. At production probe geometry that copied hundreds of
        MB per touched layer even when only one expert needed at most 2K rows.
        This produces the same uniform-over-ring sample distribution while
        gathering only selected activation rows.
        """
        wanted = [int(e) for e in expert_indices]
        if not wanted:
            return {}
        with self._cal_ring_lock:
            if not self._cal_ring_x:
                return {}
            x_list = list(self._cal_ring_x)
            idx_list = list(self._cal_ring_indices)
            latent_versions = list(self._cal_ring_latent_versions)
        if len(latent_versions) == len(x_list):
            current_version = int(self._surrogate_latent_version)
            compatible = [
                index
                for index, latent_version in enumerate(latent_versions)
                if latent_version == current_version
            ]
            x_list = [x_list[index] for index in compatible]
            idx_list = [idx_list[index] for index in compatible]
            if not x_list:
                return {}
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        result: dict[int, torch.Tensor] = {}
        d = int(x_list[0].shape[-1])
        for eid in wanted:
            row_ids: list[torch.Tensor] = []
            counts: list[int] = []
            for idx in idx_list:
                rows = (idx == eid).any(dim=-1).nonzero(as_tuple=True)[0]
                row_ids.append(rows)
                counts.append(int(rows.numel()))
            total = sum(counts)
            if total < int(min_tokens_per_expert):
                continue
            keep = min(total, int(max_tokens_per_expert))
            if total > keep:
                selected = torch.randperm(total)[:keep]
                if temporal_order:
                    # Event-triggered fitting uses the older half and
                    # acceptance uses the newer half. Sorting creates a
                    # disjoint prequential holdout instead of randomly
                    # interleaving fit and acceptance samples.
                    selected = selected.sort().values
            else:
                selected = torch.arange(total)
            ends = torch.tensor(counts, dtype=torch.long).cumsum(0)
            buckets = torch.bucketize(selected, ends, right=True)
            starts = torch.cat((torch.zeros(1, dtype=torch.long), ends[:-1]))
            sampled = torch.empty(keep, d, dtype=x_list[0].dtype)
            for ring_i in range(len(x_list)):
                out_pos = (buckets == ring_i).nonzero(as_tuple=True)[0]
                if out_pos.numel() == 0:
                    continue
                local_pos = selected[out_pos] - starts[ring_i]
                sampled[out_pos] = x_list[ring_i][row_ids[ring_i][local_pos]]
            result[eid] = sampled
        return result

    def get_calibration_health_records_for_experts(
        self,
        expert_indices: list[int],
        *,
        max_tokens_per_expert: int,
        min_tokens_per_expert: int,
        temporal_order: bool = True,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Return assignment-aligned inputs, gates, logits, and real backward covectors."""

        self._last_surrogate_health_record_stats = {}
        wanted = list(dict.fromkeys(int(expert_id) for expert_id in expert_indices))
        if not wanted:
            return {}
        with self._cal_ring_lock:
            records = [dict(record) for record in self._cal_ring_records]
        latent_compatible = [
            record
            for record in records
            if record.get("latent_version") == self._surrogate_latent_version
        ]
        complete = [
            record
            for record in latent_compatible
            if record["weights"] is not None
            and record["selected_logits"] is not None
            and record["output_grad"] is not None
        ]
        self._last_surrogate_health_record_stats = {
            "health_records_total": float(len(records)),
            "health_records_latent_compatible": float(len(latent_compatible)),
            "health_records_with_weights": float(
                sum(record["weights"] is not None for record in latent_compatible)
            ),
            "health_records_with_logits": float(
                sum(
                    record["selected_logits"] is not None
                    for record in latent_compatible
                )
            ),
            "health_records_with_output_grad": float(
                sum(record["output_grad"] is not None for record in latent_compatible)
            ),
            "health_records_complete": float(len(complete)),
        }
        # Non-blocking device-to-host copies are fenced per record. Waiting on
        # these historical events avoids synchronizing unrelated foreground
        # training work that was enqueued after the calibration sample.
        for record in complete:
            for event_name in ("forward_ready_event", "output_grad_ready_event"):
                ready_event = record.get(event_name)
                if ready_event is not None:
                    ready_event.synchronize()
        # Partition each record once. The old expert-major loop rescanned the
        # full [tokens, top_k] assignment matrix for every requested expert,
        # which dominated the asynchronous fitter when top_k=24.
        entries_by_expert: dict[
            int, list[tuple[dict[str, object], torch.Tensor]]
        ] = {expert_id: [] for expert_id in wanted}
        counts_by_expert: dict[int, list[int]] = {
            expert_id: [] for expert_id in wanted
        }
        features_by_expert: dict[int, list[torch.Tensor]] = {
            expert_id: [] for expert_id in wanted
        }
        wanted_lut = torch.full(
            (self.n_routed_experts,), -1, dtype=torch.long
        )
        wanted_lut[torch.tensor(wanted, dtype=torch.long)] = torch.arange(
            len(wanted), dtype=torch.long
        )
        for record in complete:
            record_indices = record["indices"]
            local_ids = wanted_lut.index_select(
                0, record_indices.reshape(-1).long()
            ).reshape_as(record_indices)
            all_matches = (local_ids >= 0).nonzero(as_tuple=False)
            matched_local_ids = local_ids[
                all_matches[:, 0], all_matches[:, 1]
            ]
            group_order = matched_local_ids.argsort(stable=True)
            grouped_local_ids = matched_local_ids.index_select(0, group_order)
            grouped_matches = all_matches.index_select(0, group_order)
            grouped_counts = torch.bincount(
                grouped_local_ids,
                minlength=len(wanted),
            )
            token_rows = grouped_matches[:, 0]
            slots = grouped_matches[:, 1]
            grouped_weights = record["weights"][token_rows, slots].float()
            grouped_logits = record["selected_logits"].index_select(
                0, token_rows
            ).float()
            grouped_selected_value = grouped_logits.gather(
                1, slots.reshape(-1, 1)
            ).squeeze(1)
            grouped_margin = grouped_selected_value - grouped_logits.amin(dim=1)
            grouped_covector_norm = (
                record["output_grad"]
                .index_select(0, token_rows)
                .float()
                .square()
                .sum(dim=1)
                .sqrt()
            )
            grouped_features = torch.stack(
                (grouped_weights, grouped_margin, grouped_covector_norm),
                dim=1,
            )
            group_start = 0
            for local_id, expert_id in enumerate(wanted):
                group_end = group_start + int(grouped_counts[local_id])
                matches = grouped_matches[group_start:group_end]
                entries_by_expert[expert_id].append((record, matches))
                counts_by_expert[expert_id].append(int(matches.shape[0]))
                features_by_expert[expert_id].append(
                    grouped_features[group_start:group_end]
                )
                group_start = group_end

        result: dict[int, dict[str, torch.Tensor]] = {}
        for expert_id in wanted:
            entries = entries_by_expert[expert_id]
            counts = counts_by_expert[expert_id]
            stratum_features = features_by_expert[expert_id]
            total = sum(counts)
            if total < int(min_tokens_per_expert):
                continue
            keep = min(total, int(max_tokens_per_expert))
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                1_000_003 * int(self._surrogate_latent_version)
                + 9_973 * int(self.moe_idx)
                + 101 * int(expert_id)
                + len(complete)
            )
            stratified = (
                os.environ.get("MESH_SURROGATE_STRATIFIED_RESERVOIR", "0") == "1"
                and total > keep
                and len(stratum_features) == len(complete)
            )
            if stratified:
                features = torch.cat(stratum_features, dim=0)
                medians = features.median(dim=0).values
                high = features >= medians.unsqueeze(0)
                # Recency is deliberately separate from utility. It prevents a
                # burst of recent easy traffic from evicting older hard cases.
                temporal_high = torch.arange(total) >= (total // 2)
                strata = (
                    high[:, 0].to(torch.long)
                    + 2 * high[:, 1].to(torch.long)
                    + 4 * high[:, 2].to(torch.long)
                    + 8 * temporal_high.to(torch.long)
                )
                selected_parts: list[torch.Tensor] = []
                selected_mask = torch.zeros(total, dtype=torch.bool)
                present = [
                    stratum
                    for stratum in range(16)
                    if bool((strata == stratum).any())
                ]
                quota = max(1, keep // max(1, len(present)))
                for stratum in present:
                    candidates = (strata == stratum).nonzero(as_tuple=True)[0]
                    take = min(quota, int(candidates.numel()))
                    order = torch.randperm(
                        int(candidates.numel()), generator=generator
                    )[:take]
                    chosen = candidates.index_select(0, order)
                    selected_parts.append(chosen)
                    selected_mask[chosen] = True
                selected = torch.cat(selected_parts) if selected_parts else torch.empty(0, dtype=torch.long)
                remaining = keep - int(selected.numel())
                if remaining > 0:
                    candidates = (~selected_mask).nonzero(as_tuple=True)[0]
                    order = torch.randperm(
                        int(candidates.numel()), generator=generator
                    )[:remaining]
                    selected = torch.cat((selected, candidates.index_select(0, order)))
            else:
                selected = (
                    torch.randperm(total, generator=generator)[:keep]
                    if total > keep
                    else torch.arange(total)
                )
            if temporal_order:
                selected = selected.sort().values
            ends = torch.tensor(counts, dtype=torch.long).cumsum(0)
            buckets = torch.bucketize(selected, ends, right=True)
            starts = torch.cat((torch.zeros(1, dtype=torch.long), ends[:-1]))
            fields: dict[str, list[torch.Tensor]] = {
                "x": [],
                "weight": [],
                "selected_logits": [],
                "selected_slot": [],
                "output_grad": [],
                "source_token_count": [],
            }
            for ring_index, (record, matches) in enumerate(entries):
                output_positions = (buckets == ring_index).nonzero(as_tuple=True)[0]
                if output_positions.numel() == 0:
                    continue
                local_positions = selected[output_positions] - starts[ring_index]
                chosen = matches.index_select(0, local_positions)
                token_rows = chosen[:, 0]
                slots = chosen[:, 1]
                fields["x"].append(record["x"].index_select(0, token_rows))
                fields["weight"].append(
                    record["weights"][token_rows, slots]
                )
                fields["selected_logits"].append(
                    record["selected_logits"].index_select(0, token_rows)
                )
                fields["selected_slot"].append(slots)
                fields["output_grad"].append(
                    record["output_grad"].index_select(0, token_rows)
                )
                fields["source_token_count"].append(
                    torch.full(
                        (int(token_rows.numel()),),
                        int(record["source_token_count"]),
                        dtype=torch.int64,
                    )
                )
            if fields["x"]:
                result[expert_id] = {
                    name: torch.cat(values, dim=0)
                    for name, values in fields.items()
                }
        self._last_surrogate_health_record_stats.update(
            {
                "health_requested_experts": float(len(wanted)),
                "health_sampled_experts": float(len(result)),
                "health_sampled_rows": float(
                    sum(int(record["x"].shape[0]) for record in result.values())
                ),
            }
        )
        return result

    def cache_calibration_data(
        self,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        x_flat: torch.Tensor,
    ):
        """Legacy: cache inputs/indices for surrogate refit (shared expert x_flat only).

        For routed experts, use append_calibration_sample() from the training forward
        instead. This method is kept only for x_flat caching (shared expert surrogates).
        """
        # Routed expert data now comes from the rolling ring buffer — only cache x_flat
        # for shared expert refit (when n_shared_experts > 0).
        if self.n_shared_experts > 0:
            self._cal_cache_x_flat = x_flat.detach().clone()

    def refit_surrogates(self, expert_indices: Optional[set] = None, n_steps: int = 20):
        """Refit routed surrogates from ring buffer calibration data.

        By default refits non-owned surrogates (using real expert as target).
        Filters on CPU, transfers per-expert token slices to GPU for fitting.
        """
        if self._surrogate_transactional_publication:
            raise RuntimeError(
                "transactional surrogate publication requires staged vectorized refits"
            )
        if self._surrogates is None:
            return
        device = self._surr_W_down_buf.device
        expert_input_cpu, cal_indices_cpu = self.get_calibration_data(device=None)
        if expert_input_cpu is None:
            return
        for i in range(self.n_routed_experts):
            if expert_indices is not None and i not in expert_indices:
                continue
            if i in self._owned_experts:
                continue
            mask = (cal_indices_cpu == i).any(dim=-1)
            if not mask.any():
                continue
            ti = mask.nonzero(as_tuple=True)[0]
            expert_slice = expert_input_cpu[ti].to(device)
            with torch.no_grad():
                targets = self._run_expert(i, expert_slice)
            self._surrogates[i].fit_from_data(expert_slice, targets, n_steps=n_steps)
            self._surr_latent_version_buf[i].fill_(self._surrogate_latent_version)
        self.invalidate_surrogate_cache()

    def refit_owned_surrogates(self, n_steps: int = 20) -> set:
        """Refit surrogates for OWNED experts from ring buffer calibration data.

        Called when non-owned experts have been dropped. Each composer refits
        surrogates for experts it owns (has real weights), then sends the fitted
        surrogate weights to peers who lack the real expert.

        Returns:
            Set of expert indices that were actually refit (had calibration data).
        """
        if self._surrogate_transactional_publication:
            raise RuntimeError(
                "transactional surrogate publication requires staged vectorized refits"
            )
        refit_set = set()
        if self._surrogates is None or self._owned_experts is None:
            return refit_set
        device = self._surr_W_down_buf.device
        expert_input_cpu, cal_indices_cpu = self.get_calibration_data(device=None)
        if expert_input_cpu is None:
            return refit_set
        for i in self._owned_experts:
            mask = (cal_indices_cpu == i).any(dim=-1)
            if not mask.any():
                continue
            ti = mask.nonzero(as_tuple=True)[0]
            expert_slice = expert_input_cpu[ti].to(device)
            with torch.no_grad():
                targets = self._run_expert(i, expert_slice)
            self._surrogates[i].fit_from_data(expert_slice, targets, n_steps=n_steps)
            self._surr_version_buf[i].add_(1)
            self._surr_age_buf[i].zero_()
            self._surr_latent_version_buf[i].fill_(self._surrogate_latent_version)
            refit_set.add(i)
        self.invalidate_surrogate_cache()
        return refit_set

    def refit_single_owned_expert(self, expert_idx: int, n_steps: int = 20) -> bool:
        """Refit surrogate for a single owned expert from ring buffer data.

        Returns True if the expert was actually refit (had calibration data).
        Does NOT call invalidate_surrogate_cache — caller batches that.
        Filters on CPU first, then transfers only this expert's token slice to GPU.
        """
        if self._surrogate_transactional_publication:
            raise RuntimeError(
                "transactional surrogate publication requires staged vectorized refits"
            )
        if self._surrogates is None:
            return False
        if self._owned_experts is None or expert_idx not in self._owned_experts:
            return False
        # Filter on CPU to avoid transferring the full buffer to GPU
        expert_input_cpu, cal_indices_cpu = self.get_calibration_data(device=None)
        if expert_input_cpu is None:
            return False
        mask = (cal_indices_cpu == expert_idx).any(dim=-1)
        if not mask.any():
            return False
        ti = mask.nonzero(as_tuple=True)[0]
        # Transfer only the filtered tokens to GPU
        device = self._surr_W_down_buf.device
        expert_slice = expert_input_cpu[ti].to(device)
        with torch.no_grad():
            targets = self._run_expert(expert_idx, expert_slice)
        self._surrogates[expert_idx].fit_from_data(expert_slice, targets, n_steps=n_steps)
        self._surr_version_buf[expert_idx].add_(1)
        self._surr_age_buf[expert_idx].zero_()
        self._surr_latent_version_buf[expert_idx].fill_(
            self._surrogate_latent_version
        )
        return True

    def refit_batch_owned_experts(self, expert_indices: list[int], n_steps: int = 20) -> set:
        """Refit surrogates for multiple owned experts, sharing the calibration fetch.

        Calls get_calibration_data() once (not per expert), then filters and fits
        each expert individually. Avoids redundant ring buffer concatenation when
        refitting many experts on the same layer.

        Returns set of expert indices that were actually refit.
        Does NOT call invalidate_surrogate_cache — caller batches that.
        """
        if self._surrogate_transactional_publication:
            raise RuntimeError(
                "transactional surrogate publication requires staged vectorized refits"
            )
        if self._surrogates is None:
            return set()
        if self._owned_experts is None:
            return set()
        # Single calibration fetch for all experts on this layer
        expert_input_cpu, cal_indices_cpu = self.get_calibration_data(device=None)
        if expert_input_cpu is None:
            return set()
        device = self._surr_W_down_buf.device
        refit_set = set()
        for expert_idx in expert_indices:
            if expert_idx not in self._owned_experts:
                continue
            mask = (cal_indices_cpu == expert_idx).any(dim=-1)
            if not mask.any():
                continue
            ti = mask.nonzero(as_tuple=True)[0]
            expert_slice = expert_input_cpu[ti].to(device)
            with torch.no_grad():
                targets = self._run_expert(expert_idx, expert_slice)
            self._surrogates[expert_idx].fit_from_data(expert_slice, targets, n_steps=n_steps)
            self._surr_version_buf[expert_idx].add_(1)
            self._surr_age_buf[expert_idx].zero_()
            self._surr_latent_version_buf[expert_idx].fill_(
                self._surrogate_latent_version
            )
            refit_set.add(expert_idx)
        return refit_set

    def refit_batch_vectorized(
        self,
        expert_indices: list[int],
        n_steps: int = 20,
        lr: float = 1e-3,
        max_tokens_per_expert: int = 2048,
        min_tokens_per_expert: int = 16,
        fit_batch_size: int = 512,
        defer_event_publication: bool = False,
        target_parameter_overrides: Mapping[
            int, Mapping[str, torch.Tensor]
        ] | None = None,
    ) -> set:
        """Vectorized batch refit: all experts in one layer simultaneously via BMM.

        Instead of fitting each surrogate independently (E × n_steps sequential Adam
        iterations), stacks all surrogate weights into (E, d, rank) and (E, rank, d)
        tensors and uses batched matrix multiply. This reduces kernel launches from
        E × n_steps × ~6 ops to n_steps × ~6 ops — typically 100x fewer.

        Target generation (running the real expert) is still per-expert since ternary
        packed experts have different weights. Calibration data is filtered and
        subsampled on CPU to bound GPU memory, then transferred per-expert.

        Args:
            expert_indices: List of expert IDs to refit (must be owned).
            n_steps: Number of Adam steps for fitting.
            lr: Learning rate for the fitting optimizer.
            max_tokens_per_expert: Max calibration tokens kept per expert (subsampled
                to bound GPU memory; fitting mini-batches sample from this pool).
            min_tokens_per_expert: Skip experts with fewer calibration tokens than this.

        Returns:
            Set of expert indices that were actually refit (had calibration data).
        """
        self._last_surrogate_refit_timing = {}
        self._last_surrogate_publication_stats = {}
        profile_refit = (
            os.environ.get("MESH_SURROGATE_REFIT_PROFILE", "0") == "1"
        )

        def _profile_mark() -> float:
            if profile_refit and torch.cuda.is_available():
                refit_device = (
                    self._surr_W_down_buf.device
                    if self._surr_W_down_buf is not None
                    else next(self.parameters()).device
                )
                torch.cuda.synchronize(refit_device)
            return time.perf_counter()

        total_started = _profile_mark()
        if self._surrogates is None or self._owned_experts is None:
            return set()
        with self._surrogate_semantic_lock:
            fit_latent_version = int(self._surrogate_latent_version)
            fit_evidence_invalidation_generation = int(
                self._surrogate_evidence_invalidation_generation
            )

        if self._surrogate_transactional_publication:
            # An accepted candidate is immutable until its authenticated wire
            # transaction commits. Re-fitting the same row in the meantime
            # would silently change the result behind an already-issued
            # version/checksum manifest.
            pending = set(self._pending_surrogate_transaction_payloads)
            expert_indices = [
                int(expert_idx)
                for expert_idx in expert_indices
                if int(expert_idx) not in pending
            ]
            if not expert_indices:
                return set()

        health_records: dict[int, dict[str, torch.Tensor]] = {}
        sample_started = _profile_mark()
        if self._surrogate_event_trigger:
            health_records = self.get_calibration_health_records_for_experts(
                expert_indices,
                max_tokens_per_expert=max_tokens_per_expert,
                min_tokens_per_expert=min_tokens_per_expert,
                temporal_order=True,
            )
            samples = {
                expert_id: record["x"]
                for expert_id, record in health_records.items()
            }
        else:
            samples = self.get_calibration_samples_for_experts(
                expert_indices,
                max_tokens_per_expert=max_tokens_per_expert,
                min_tokens_per_expert=min_tokens_per_expert,
                temporal_order=False,
            )
        if not samples:
            self._last_surrogate_refit_timing.update(
                self._last_surrogate_health_record_stats
            )
            return set()
        sample_finished = _profile_mark()

        device = self._surr_W_down_buf.device
        d = next(iter(samples.values())).shape[-1]
        self._surr_W_down_buf.shape[-1]

        # Phase 1: Filter and subsample on CPU, then transfer per-expert to GPU.
        # This avoids putting the full calibration ring on GPU (can be multi-GB).
        active_experts: list[int] = []
        inputs_list: list[torch.Tensor] = []
        targets_list: list[torch.Tensor] = []
        weights_list: list[torch.Tensor] = []
        covectors_list: list[torch.Tensor] = []
        selected_logits_list: list[torch.Tensor] = []
        selected_slots_list: list[torch.Tensor] = []
        real_vjps_list: list[torch.Tensor] = []
        derivative_fit = self._surrogate_event_trigger and self._expert_input_vjp_mode in {
            "mixed_vjp",
            "full_control_variate",
        }

        target_started = _profile_mark()
        for expert_idx in expert_indices:
            if expert_idx not in self._owned_experts:
                continue
            expert_slice_cpu = samples.get(int(expert_idx))
            if expert_slice_cpu is None:
                continue

            # Transfer subsampled slice to GPU for target generation
            expert_slice = expert_slice_cpu.to(device)
            with torch.no_grad():
                override = (
                    None
                    if target_parameter_overrides is None
                    else target_parameter_overrides.get(int(expert_idx))
                )
                targets = self._run_expert_with_parameters(
                    expert_idx,
                    expert_slice,
                    override,
                )

            inputs_list.append(expert_slice)
            targets_list.append(targets)
            if self._surrogate_event_trigger:
                record = health_records[int(expert_idx)]
                weights_list.append(record["weight"].to(device))
                covectors_list.append(record["output_grad"].to(device))
                selected_logits_list.append(record["selected_logits"].to(device))
                selected_slots_list.append(record["selected_slot"].to(device))
                if derivative_fit:
                    fit_count = max(1, int(expert_slice.shape[0]) // 2)
                    with torch.enable_grad():
                        vjp_input = (
                            expert_slice[:fit_count]
                            .detach()
                            .clone()
                            .requires_grad_(True)
                        )
                        exact_output = self._run_expert_with_parameters(
                            expert_idx,
                            vjp_input,
                            override,
                        )
                        exact_covector = (
                            record["output_grad"][:fit_count].to(device)
                            * record["weight"][:fit_count]
                            .to(device)
                            .unsqueeze(1)
                        )
                        real_vjp = torch.autograd.grad(
                            (exact_output * exact_covector).sum(),
                            vjp_input,
                            create_graph=False,
                        )[0]
                    real_vjps_list.append(real_vjp.detach())
            active_experts.append(expert_idx)

        if not active_experts:
            return set()
        target_finished = _profile_mark()

        E = len(active_experts)

        # Phase 2: Pad to uniform length and stack into (E, max_n, d).
        pack_started = _profile_mark()
        max_n = max(x.shape[0] for x in inputs_list)
        max_n = ((max_n + 15) // 16) * 16  # Align for tensor cores

        all_inputs = torch.zeros(E, max_n, d, device=device, dtype=inputs_list[0].dtype)
        all_targets = torch.zeros(E, max_n, d, device=device, dtype=targets_list[0].dtype)
        token_counts = torch.empty(E, device=device, dtype=torch.float32)
        if self._surrogate_event_trigger:
            top_k = int(selected_logits_list[0].shape[-1])
            all_weights = torch.zeros(E, max_n, device=device, dtype=torch.float32)
            all_covectors = torch.zeros_like(all_inputs)
            all_selected_logits = torch.zeros(
                E,
                max_n,
                top_k,
                device=device,
                dtype=selected_logits_list[0].dtype,
            )
            all_selected_slots = torch.zeros(
                E, max_n, device=device, dtype=torch.long
            )
        else:
            all_weights = all_covectors = all_selected_logits = all_selected_slots = None
        all_real_vjps = torch.zeros_like(all_inputs) if derivative_fit else None

        for i in range(E):
            n = inputs_list[i].shape[0]
            all_inputs[i, :n] = inputs_list[i]
            all_targets[i, :n] = targets_list[i]
            token_counts[i] = float(n)
            if self._surrogate_event_trigger:
                all_weights[i, :n] = weights_list[i].float()
                all_covectors[i, :n] = covectors_list[i]
                all_selected_logits[i, :n] = selected_logits_list[i]
                all_selected_slots[i, :n] = selected_slots_list[i]
                if derivative_fit:
                    vjp_n = int(real_vjps_list[i].shape[0])
                    all_real_vjps[i, :vjp_n] = real_vjps_list[i]

        del inputs_list, targets_list

        # Phase 3: Clone surrogate weights for gradient computation.
        idx_tensor = torch.tensor(active_experts, device=device, dtype=torch.long)
        published_down = self._surr_W_down_buf[idx_tensor].clone()
        published_up = self._surr_W_up_buf[idx_tensor].clone()
        W_down = published_down.clone().requires_grad_(True)  # (E, d, rank)
        W_up = published_up.clone().requires_grad_(True)  # (E, rank, d)
        closed_form_affine = (
            self._surr_gain_buf is not None
            and os.environ.get("MESH_SURROGATE_AFFINE_CLOSED_FORM", "1") == "1"
        )
        if self._surr_gain_buf is not None:
            published_gain = self._surr_gain_buf[idx_tensor].clone()
            published_offset = self._surr_offset_buf[idx_tensor].clone()
            gain = published_gain.clone().requires_grad_(not closed_form_affine)
            offset = published_offset.clone().requires_grad_(not closed_form_affine)
            fit_parameters = [W_down, W_up]
            if not closed_form_affine:
                fit_parameters.extend((gain, offset))
        else:
            published_gain = published_offset = gain = offset = None
            fit_parameters = [W_down, W_up]

        fused_fit_adam = (
            device.type == "cuda"
            and os.environ.get("MESH_SURROGATE_FUSED_FIT_ADAM", "1") == "1"
        )
        opt = torch.optim.Adam(
            fit_parameters,
            lr=lr,
            fused=fused_fit_adam,
        )
        if int(fit_batch_size) < 1:
            raise ValueError("fit_batch_size must be positive")
        bs = min(int(fit_batch_size), max_n)
        if self._surrogate_event_trigger:
            fit_counts = (token_counts / 2.0).floor().clamp_min(1.0)
        else:
            fit_counts = token_counts
        pack_finished = _profile_mark()

        # Phase 4: Batched fitting via BMM — all experts simultaneously.
        # Loss: per-expert mean MSE summed across experts (matches gradient scale
        # of fitting each expert independently with mean reduction).
        optimize_started = _profile_mark()
        for _ in range(n_steps):
            # Vectorized random index generation: (E, bs) in [0, token_counts[i])
            rand_vals = torch.rand(E, bs, device=device)
            batch_idx = (rand_vals * fit_counts.unsqueeze(1)).long()
            batch_idx.clamp_(max=max_n - 1)

            # Gather mini-batches: (E, bs, d)
            idx_expand = batch_idx.unsqueeze(-1).expand(-1, -1, d)
            x = torch.gather(all_inputs, 1, idx_expand)
            t = torch.gather(all_targets, 1, idx_expand)

            with torch.enable_grad():
                preactivation = torch.bmm(x, W_down)  # (E, bs, rank)
                activated = torch.relu(preactivation)
                pred = torch.bmm(activated.square(), W_up)  # (E, bs, d)
                if gain is not None:
                    pred = pred * gain.unsqueeze(1) + offset.unsqueeze(1)

                if self._surrogate_event_trigger:
                    from mesh.model.parallax_evolution import (
                        batched_surrogate_health_components,
                    )

                    gathered_weights = torch.gather(all_weights, 1, batch_idx)
                    gathered_covectors = torch.gather(all_covectors, 1, idx_expand)
                    logits_index = batch_idx.unsqueeze(-1).expand(-1, -1, top_k)
                    gathered_logits = torch.gather(
                        all_selected_logits, 1, logits_index
                    )
                    gathered_slots = torch.gather(
                        all_selected_slots, 1, batch_idx
                    )
                    per_expert_health = batched_surrogate_health_components(
                        t,
                        pred,
                        gathered_weights,
                        gathered_covectors,
                        selected_logits=gathered_logits,
                        selected_slot=gathered_slots,
                        router_scaling_factor=float(self.router.scaling_factor),
                    )["total"].mean(dim=1)
                    loss = per_expert_health.sum()
                    if derivative_fit:
                        target_vjp = torch.gather(all_real_vjps, 1, idx_expand)
                        effective_covector = (
                            gathered_covectors
                            * gathered_weights.unsqueeze(-1)
                        )
                        if gain is not None:
                            effective_covector = (
                                effective_covector * gain.unsqueeze(1)
                            )
                        hidden_covector = torch.bmm(
                            effective_covector,
                            W_up.transpose(1, 2),
                        )
                        predicted_vjp = torch.bmm(
                            hidden_covector * (2.0 * activated),
                            W_down.transpose(1, 2),
                        )
                        vjp_denominator = (
                            target_vjp.float().square().sum(dim=-1).clamp_min(1e-8)
                        )
                        vjp_loss = (
                            (predicted_vjp.float() - target_vjp.float())
                            .square()
                            .sum(dim=-1)
                            / vjp_denominator
                        ).mean(dim=1)
                        loss = loss + 0.25 * vjp_loss.sum()
                else:
                    # Each expert's gradient matches independent mean-MSE fitting.
                    loss = (pred - t).square().mean(dim=(1, 2)).sum()

                opt.zero_grad()
                loss.backward()
                opt.step()
        optimize_finished = _profile_mark()
        affine_started = _profile_mark()
        candidate_raw_pred_batch = None
        if gain is not None and closed_form_affine:
            from mesh.model.parallax_evolution import fit_batched_affine_calibration

            candidate_raw_pred_batch = torch.bmm(
                torch.relu(torch.bmm(all_inputs, W_down)).square(),
                W_up,
            )
            positions = torch.arange(max_n, device=device).unsqueeze(0)
            affine_fit_mask = positions < fit_counts.long().unsqueeze(1)
            affine_weights = (
                all_weights.square() if self._surrogate_event_trigger else None
            )
            fitted_gain, fitted_offset = fit_batched_affine_calibration(
                candidate_raw_pred_batch,
                all_targets,
                weights=affine_weights,
                valid_mask=affine_fit_mask,
                prior_gain=published_gain,
                prior_offset=published_offset,
            )
            with torch.no_grad():
                gain.copy_(fitted_gain.to(gain))
                offset.copy_(fitted_offset.to(offset))
        affine_finished = _profile_mark()

        # Phase 5: held-out acceptance and atomic publication.  The working
        # tensors above never enter live forward/router credit before this copy.
        from mesh.model.parallax_evolution import (
            batched_surrogate_health_components,
            evaluate_publication_candidate,
        )

        acceptance_started = _profile_mark()
        candidates: list[
            tuple[
                int,
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                int,
                object | None,
            ]
        ] = []
        health_stats: dict[int, dict[str, float]] = {}
        candidate_down_batch = W_down.detach()
        candidate_up_batch = W_up.detach()
        candidate_gain_batch = None if gain is None else gain.detach()
        candidate_offset_batch = None if offset is None else offset.detach()
        published_components_batch = None
        candidate_components_batch = None
        candidate_fit_components_batch = None
        accept_mask = None
        fit_mask = None
        if self._surrogate_event_trigger:
            holdout_starts = (token_counts.long() // 2).clamp_min(1)
            token_counts_long = token_counts.long()
            accept_counts = token_counts_long - holdout_starts
            fit_width = int(holdout_starts.max())
            accept_width = int(accept_counts.max())
            fit_positions = torch.arange(fit_width, device=device).unsqueeze(0)
            accept_positions = torch.arange(
                accept_width, device=device
            ).unsqueeze(0)
            fit_mask = fit_positions < holdout_starts.unsqueeze(1)
            accept_mask = accept_positions < accept_counts.unsqueeze(1)
            fit_indices = fit_positions.expand(E, -1)
            accept_indices = (
                holdout_starts.unsqueeze(1) + accept_positions
            ).clamp_max(max_n - 1)

            def _gather_sample_rows(
                values: torch.Tensor,
                indices: torch.Tensor,
            ) -> torch.Tensor:
                if values.ndim == 2:
                    return torch.gather(values, 1, indices)
                index = indices.unsqueeze(-1).expand(
                    -1, -1, values.shape[-1]
                )
                return torch.gather(values, 1, index)

            accept_inputs = _gather_sample_rows(all_inputs, accept_indices)
            accept_targets = _gather_sample_rows(all_targets, accept_indices)
            fit_targets = _gather_sample_rows(all_targets, fit_indices)
            assert all_weights is not None
            assert all_covectors is not None
            assert all_selected_logits is not None
            assert all_selected_slots is not None
            accept_weights = _gather_sample_rows(all_weights, accept_indices)
            accept_covectors = _gather_sample_rows(
                all_covectors, accept_indices
            )
            accept_logits = _gather_sample_rows(
                all_selected_logits, accept_indices
            )
            accept_slots = _gather_sample_rows(
                all_selected_slots, accept_indices
            )
            fit_weights = _gather_sample_rows(all_weights, fit_indices)
            fit_covectors = _gather_sample_rows(all_covectors, fit_indices)
            fit_logits = _gather_sample_rows(
                all_selected_logits, fit_indices
            )
            fit_slots = _gather_sample_rows(all_selected_slots, fit_indices)

            published_pred_batch = torch.bmm(
                torch.relu(
                    torch.bmm(accept_inputs, published_down)
                ).square(),
                published_up,
            )
            candidate_pred_batch = candidate_raw_pred_batch
            if candidate_pred_batch is None:
                candidate_pred_batch = torch.bmm(
                    torch.relu(torch.bmm(all_inputs, candidate_down_batch)).square(),
                    candidate_up_batch,
                )
            if candidate_gain_batch is not None:
                published_pred_batch = (
                    published_pred_batch * published_gain.unsqueeze(1)
                    + published_offset.unsqueeze(1)
                )
                candidate_pred_batch = (
                    candidate_pred_batch * candidate_gain_batch.unsqueeze(1)
                    + candidate_offset_batch.unsqueeze(1)
                )
            candidate_accept_pred_batch = _gather_sample_rows(
                candidate_pred_batch, accept_indices
            )
            candidate_fit_pred_batch = _gather_sample_rows(
                candidate_pred_batch, fit_indices
            )
            published_components_batch = batched_surrogate_health_components(
                accept_targets,
                published_pred_batch,
                accept_weights,
                accept_covectors,
                selected_logits=accept_logits,
                selected_slot=accept_slots,
                valid_mask=accept_mask,
                router_scaling_factor=float(self.router.scaling_factor),
            )
            candidate_components_batch = batched_surrogate_health_components(
                accept_targets,
                candidate_accept_pred_batch,
                accept_weights,
                accept_covectors,
                selected_logits=accept_logits,
                selected_slot=accept_slots,
                valid_mask=accept_mask,
                router_scaling_factor=float(self.router.scaling_factor),
            )
            candidate_fit_components_batch = batched_surrogate_health_components(
                fit_targets,
                candidate_fit_pred_batch,
                fit_weights,
                fit_covectors,
                selected_logits=fit_logits,
                selected_slot=fit_slots,
                valid_mask=fit_mask,
                router_scaling_factor=float(self.router.scaling_factor),
            )
        with torch.no_grad():
            for row, expert_idx in enumerate(active_experts):
                candidate_down = candidate_down_batch[row]
                candidate_up = candidate_up_batch[row]
                count = int(token_counts[row])
                start = max(1, count // 2) if self._surrogate_event_trigger else 0
                x_accept = all_inputs[row, start:count]

                def _predict(
                    x_value: torch.Tensor,
                    down_value: torch.Tensor,
                    up_value: torch.Tensor,
                    gain_value: torch.Tensor | None,
                    offset_value: torch.Tensor | None,
                ) -> torch.Tensor:
                    value = torch.relu(x_value @ down_value).square() @ up_value
                    if gain_value is not None:
                        value = value * gain_value + offset_value
                    return value

                if self._surrogate_event_trigger and x_accept.shape[0] > 0:
                    accept_weight = all_weights[row, start:count]
                    accept_covector = all_covectors[row, start:count]
                    assert published_components_batch is not None
                    assert candidate_components_batch is not None
                    assert accept_mask is not None
                    row_accept_mask = accept_mask[row]
                    published_components = {
                        name: values[row, row_accept_mask]
                        for name, values in published_components_batch.items()
                    }
                    candidate_components = {
                        name: values[row, row_accept_mask]
                        for name, values in candidate_components_batch.items()
                    }
                    published_error = published_components["total"]
                    candidate_error = candidate_components["total"]
                    published_mean = float(published_error.mean())
                    if self._surrogate_event_min_raw_health > 0.0:
                        low_threshold = 0.5 * self._surrogate_event_min_raw_health
                        if published_mean <= low_threshold:
                            self._surr_trigger_armed_buf[expert_idx].fill_(True)
                    expert_health = {
                        "published_total": published_mean,
                        "candidate_total": float(candidate_error.mean()),
                        "calibration_samples": float(count),
                        "fit_samples": float(start),
                        "holdout_samples": float(max(0, count - start)),
                    }
                    expert_health.update(
                        self._consume_surrogate_post_apply_audit(
                            int(expert_idx),
                            published_mean_error=published_mean,
                            inputs=accept_inputs[row, row_accept_mask],
                            targets=accept_targets[row, row_accept_mask],
                            route_weights=accept_weights[row, row_accept_mask],
                            downstream_covectors=accept_covectors[
                                row, row_accept_mask
                            ],
                            selected_logits=accept_logits[row, row_accept_mask],
                            selected_slots=accept_slots[row, row_accept_mask],
                        )
                    )
                    for component_name in (
                        "forward",
                        "router_utility",
                        "coherent_bias",
                        "tail_multiplier",
                    ):
                        expert_health[f"published_{component_name}"] = float(
                            published_components[component_name].mean()
                        )
                        expert_health[f"candidate_{component_name}"] = float(
                            candidate_components[component_name].mean()
                        )

                    # The first/second temporal halves form a cross-window
                    # distribution audit. It is deliberately raw and
                    # pre-control-variate; a candidate that only helps its fit
                    # window receives an uncertainty penalty.
                    fit_end = min(start, count)
                    cross_distribution_shift = 0.0
                    if fit_end > 0:
                        assert candidate_fit_components_batch is not None
                        assert fit_mask is not None
                        fit_error = candidate_fit_components_batch["total"][
                            row, fit_mask[row]
                        ]
                        fit_mean = float(fit_error.mean())
                        accept_mean = float(candidate_error.mean())
                        cross_distribution_shift = abs(accept_mean - fit_mean) / max(
                            abs(fit_mean),
                            1e-8,
                        )
                        expert_health["candidate_fit_total"] = fit_mean
                    expert_health["cross_distribution_shift"] = float(
                        cross_distribution_shift
                    )

                    if self._expert_input_vjp_mode in {
                        "mixed_vjp",
                        "full_control_variate",
                    }:
                        vjp_count = min(128, int(x_accept.shape[0]))
                        vjp_x = x_accept[:vjp_count]
                        vjp_covector = (
                            accept_covector[:vjp_count]
                            * accept_weight[:vjp_count].unsqueeze(1)
                        )

                        def _input_vjp(
                            output_fn,
                        ) -> torch.Tensor:
                            with torch.enable_grad():
                                input_value = vjp_x.detach().clone().requires_grad_(True)
                                output_value = output_fn(input_value)
                                return torch.autograd.grad(
                                    (output_value * vjp_covector).sum(),
                                    input_value,
                                    create_graph=False,
                                )[0].detach()

                        real_vjp = _input_vjp(
                            lambda input_value: self._run_expert_with_parameters(
                                int(expert_idx),
                                input_value,
                                (
                                    None
                                    if target_parameter_overrides is None
                                    else target_parameter_overrides.get(
                                        int(expert_idx)
                                    )
                                ),
                            )
                        )
                        published_vjp = _input_vjp(
                            lambda input_value: _predict(
                                input_value,
                                published_down[row],
                                published_up[row],
                                None
                                if published_gain is None
                                else published_gain[row],
                                None
                                if published_offset is None
                                else published_offset[row],
                            )
                        )
                        candidate_vjp = _input_vjp(
                            lambda input_value: _predict(
                                input_value,
                                candidate_down,
                                candidate_up,
                                None if gain is None else gain[row].detach(),
                                None if offset is None else offset[row].detach(),
                            )
                        )
                        vjp_denominator = real_vjp.float().square().sum(dim=-1).clamp_min(
                            1e-8
                        )
                        published_vjp_error = (
                            (real_vjp.float() - published_vjp.float())
                            .square()
                            .sum(dim=-1)
                            / vjp_denominator
                        )
                        candidate_vjp_error = (
                            (real_vjp.float() - candidate_vjp.float())
                            .square()
                            .sum(dim=-1)
                            / vjp_denominator
                        )
                        published_error = (
                            published_error[:vjp_count]
                            + 0.25 * published_vjp_error
                        )
                        candidate_error = (
                            candidate_error[:vjp_count]
                            + 0.25 * candidate_vjp_error
                        )
                        expert_health["published_vjp"] = float(
                            published_vjp_error.mean()
                        )
                        expert_health["candidate_vjp"] = float(
                            candidate_vjp_error.mean()
                        )

                    # Combine measured temporal distribution shift with an age
                    # prior. A separate co-owner audit can replace the prior,
                    # but publication never assumes owner-local evidence is
                    # perfectly exchangeable for free.
                    audit_age_fraction = min(
                        1.0,
                        float(self._surr_age_buf[expert_idx])
                        / float(max(1, self._surrogate_event_max_age)),
                    )
                    risk_adjusted_candidate_error = candidate_error * (
                        1.0
                        + 0.25 * audit_age_fraction
                        + 0.25 * min(1.0, cross_distribution_shift)
                    )
                    expert_health["audit_age_fraction"] = audit_age_fraction
                    expert_health["candidate_discounted_total"] = float(
                        risk_adjusted_candidate_error.mean()
                    )
                    max_age_service = bool(
                        int(self._surr_age_buf[expert_idx])
                        >= self._surrogate_event_max_age
                    )
                    acceptance_candidate_error = (
                        candidate_error
                        if max_age_service
                        else risk_adjusted_candidate_error
                    )
                    expert_health["candidate_acceptance_total"] = float(
                        acceptance_candidate_error.mean()
                    )
                    health_stats[int(expert_idx)] = expert_health
                    from mesh.model.parallax_evolution import (
                        estimate_svd_delta_payload_bytes,
                    )

                    wire_prefix = f"moe{self.moe_idx}.expert{int(expert_idx)}."
                    wire_shapes: dict[str, tuple[int, ...]] = {
                        wire_prefix + "down_proj.weight": tuple(candidate_down.T.shape),
                        wire_prefix + "up_proj.weight": tuple(candidate_up.T.shape),
                    }
                    if gain is not None:
                        wire_shapes[wire_prefix + "gain"] = tuple(gain[row].shape)
                        wire_shapes[wire_prefix + "offset"] = tuple(offset[row].shape)
                    bytes_estimate = estimate_svd_delta_payload_bytes(
                        wire_shapes,
                        svd_rank=self._surrogate_event_svd_rank,
                    )
                    force_initial = bool(
                        int(self._surr_version_buf[expert_idx]) == 0
                    )
                    decision = evaluate_publication_candidate(
                        published_error,
                        # Ordinary admission stays conservative under age and
                        # distribution shift. At max age both models are compared
                        # on the same observed rows; retaining the candidate-only
                        # penalty there makes every retry harder and can deadlock.
                        acceptance_candidate_error,
                        bytes_estimate=bytes_estimate,
                        min_effective_samples=self._surrogate_event_min_samples,
                        z_value=self._surrogate_event_z,
                        min_lcb=self._surrogate_event_min_lcb,
                        min_raw_health=self._surrogate_event_min_raw_health,
                        min_benefit_per_byte=self._surrogate_event_network_price,
                        force_initial=force_initial,
                        max_age_service=max_age_service,
                        max_age_min_finite_samples=(
                            self._surrogate_event_max_age_min_finite_samples
                            or self._surrogate_event_min_samples
                        ),
                        max_age_error_ceiling=(
                            self._surrogate_event_max_age_error_ceiling
                        ),
                        max_age_relative_regression=(
                            self._surrogate_event_max_age_relative_regression
                        ),
                    )
                    in_cooldown = bool(
                        not force_initial
                        and not max_age_service
                        and int(self._surr_age_buf[expert_idx])
                        < self._surrogate_event_cooldown_steps
                    )
                    hysteresis_blocked = bool(
                        self._surrogate_event_min_raw_health > 0.0
                        and not force_initial
                        and not max_age_service
                        and not bool(self._surr_trigger_armed_buf[expert_idx])
                    )
                    if in_cooldown and decision.accepted:
                        decision = replace(
                            decision,
                            accepted=False,
                            forced=False,
                            reason="cooldown",
                        )
                        self._surrogate_governor_counters[
                            "cooldown_rejections"
                        ] += 1.0
                    elif hysteresis_blocked and decision.accepted:
                        decision = replace(
                            decision,
                            accepted=False,
                            forced=False,
                            reason="hysteresis_not_rearmed",
                        )
                        self._surrogate_governor_counters[
                            "hysteresis_rejections"
                        ] += 1.0
                else:
                    decision = None
                if self._surrogate_event_trigger and decision is None:
                    # A candidate without held-out health evidence is not a
                    # publication proposal. Explicitly staged/manual candidates
                    # may still use ``decision=None`` through the commit API.
                    continue
                candidates.append(
                    (
                        row,
                        int(expert_idx),
                        candidate_down,
                        candidate_up,
                        None if gain is None else gain[row].detach(),
                        None if offset is None else offset[row].detach(),
                        fit_latent_version,
                        decision,
                    )
                )
        with self._surrogate_semantic_lock:
            resolved_fit_latent_version = self._resolve_surrogate_fit_latent_version(
                fit_latent_version=fit_latent_version,
                evidence_invalidation_generation=(
                    fit_evidence_invalidation_generation
                ),
            )
            if resolved_fit_latent_version is None:
                self._last_surrogate_health_stats = {}
                return set()
            if resolved_fit_latent_version != fit_latent_version:
                fit_latent_version = resolved_fit_latent_version
                candidates = [
                    (*candidate[:-2], fit_latent_version, candidate[-1])
                    for candidate in candidates
                ]
            self._last_surrogate_health_stats = health_stats
            self._pending_surrogate_publications = candidates
            if self._surrogate_event_trigger and defer_event_publication:
                result: set[int] = set()
            else:
                result = self.commit_pending_surrogate_publications(
                    stage_only=self._surrogate_transactional_publication,
                )
        acceptance_finished = _profile_mark()
        self._last_surrogate_refit_timing = {
            **self._last_surrogate_health_record_stats,
            "sample_ms": (sample_finished - sample_started) * 1000.0,
            "target_ms": (target_finished - target_started) * 1000.0,
            "pack_ms": (pack_finished - pack_started) * 1000.0,
            "optimize_ms": (optimize_finished - optimize_started) * 1000.0,
            "affine_ms": (affine_finished - affine_started) * 1000.0,
            "acceptance_ms": (acceptance_finished - acceptance_started) * 1000.0,
            "total_ms": (acceptance_finished - total_started) * 1000.0,
            "experts": float(len(active_experts)),
        }
        return result

    def pending_surrogate_publication_tests(self) -> list[tuple[int, float]]:
        """Return non-forced candidate p-values for a wave-wide controller."""

        tests: list[tuple[int, float]] = []
        for candidate in self._pending_surrogate_publications:
            expert_idx = int(candidate[1])
            decision = candidate[-1]
            if decision is not None and not decision.forced:
                tests.append((expert_idx, float(decision.p_value)))
        return tests

    @torch.no_grad()
    def commit_pending_surrogate_publications(
        self,
        externally_accepted: set[int] | None = None,
        *,
        stage_only: bool = False,
        byte_cap: int | None = None,
    ) -> set[int]:
        """Commit one proposal wave after local or trainer-wide FDR control."""

        with self._surrogate_semantic_lock:
            return self._commit_pending_surrogate_publications(
                externally_accepted,
                stage_only=stage_only,
                byte_cap=byte_cap,
            )

    def _commit_pending_surrogate_publications(
        self,
        externally_accepted: set[int] | None,
        *,
        stage_only: bool,
        byte_cap: int | None,
    ) -> set[int]:
        """Locked implementation of surrogate proposal commit."""

        from mesh.model.parallax_evolution import (
            benjamini_hochberg_mask,
            estimate_svd_delta_payload_bytes,
            sequential_fdr_budget,
        )

        candidates = self._pending_surrogate_publications
        if not candidates:
            return set()
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, tuple) or len(candidate) != 8:
                raise ValueError(
                    f"pending surrogate candidate {index} has an invalid layout"
                )
            if int(candidate[-2]) != self._surrogate_latent_version:
                raise ValueError(
                    "latent-incompatible surrogate candidate cannot be committed: "
                    f"fit={candidate[-2]} current={self._surrogate_latent_version}"
                )

        if externally_accepted is None:
            tested = self.pending_surrogate_publication_tests()
            externally_accepted = set()
            if tested:
                mask = benjamini_hochberg_mask(
                    torch.tensor([p_value for _, p_value in tested], dtype=torch.float32),
                    sequential_fdr_budget(
                        self._surrogate_event_fdr,
                        self._surrogate_publication_wave_index,
                    ),
                )
                externally_accepted.update(
                    expert_idx
                    for (expert_idx, _), accepted in zip(tested, mask.tolist(), strict=True)
                    if accepted
                )

        candidate_byte_estimates: dict[int, int] = {}
        for candidate in candidates:
            expert_idx = int(candidate[1])
            candidate_down = candidate[2]
            candidate_up = candidate[3]
            candidate_gain = candidate[4]
            candidate_offset = candidate[5]
            decision = candidate[-1]
            if decision is not None:
                candidate_byte_estimates[expert_idx] = int(
                    decision.bytes_estimate
                )
                continue
            wire_prefix = f"moe{self.moe_idx}.expert{expert_idx}."
            wire_shapes: dict[str, tuple[int, ...]] = {
                wire_prefix + "down_proj.weight": tuple(candidate_down.T.shape),
                wire_prefix + "up_proj.weight": tuple(candidate_up.T.shape),
            }
            if candidate_gain is not None:
                wire_shapes[wire_prefix + "gain"] = tuple(candidate_gain.shape)
                wire_shapes[wire_prefix + "offset"] = tuple(candidate_offset.shape)
            candidate_byte_estimates[expert_idx] = estimate_svd_delta_payload_bytes(
                wire_shapes,
                svd_rank=self._surrogate_event_svd_rank,
            )

        revised_decisions: dict[int, object] = {}
        eligible: list[tuple[int, object | None]] = []
        for candidate in candidates:
            expert_idx = int(candidate[1])
            decision = candidate[-1]
            if decision is None:
                eligible.append((expert_idx, None))
                continue
            fdr_accepted = expert_idx in externally_accepted
            accepted = bool(
                decision.forced or (decision.accepted and fdr_accepted)
            )
            if decision.accepted and not decision.forced and not fdr_accepted:
                decision = replace(decision, accepted=False, reason="fdr_rejected")
            revised_decisions[expert_idx] = decision
            if accepted:
                eligible.append((expert_idx, decision))

        # Maximum-age service cannot monopolize a publication wave. Initial
        # bootstrap publications are not charged against the cold quota.
        cold_candidates = sorted(
            (
                (expert_idx, decision)
                for expert_idx, decision in eligible
                if decision is not None
                and bool(getattr(decision, "max_age_service", False))
                and int(self._surr_version_buf[expert_idx]) > 0
            ),
            key=lambda item: float(
                getattr(item[1], "benefit_per_byte", float("-inf"))
            ),
            reverse=True,
        )
        permitted_cold = {
            expert_idx
            for expert_idx, _ in cold_candidates[: self._surrogate_event_cold_quota]
        }
        if len(cold_candidates) > len(permitted_cold):
            for expert_idx, decision in cold_candidates:
                if expert_idx in permitted_cold:
                    continue
                revised_decisions[expert_idx] = replace(
                    decision,
                    accepted=False,
                    forced=False,
                    reason="cold_service_quota",
                )
                self._surrogate_governor_counters[
                    "cold_quota_rejections"
                ] += 1.0
            eligible = [
                (expert_idx, decision)
                for expert_idx, decision in eligible
                if not bool(getattr(decision, "max_age_service", False))
                or int(self._surr_version_buf[expert_idx]) == 0
                or expert_idx in permitted_cold
            ]

        # Apply a hard wire-byte governor after statistical eligibility. Forced
        # bootstrap/cold entries receive priority, followed by benefit/byte.
        eligible.sort(
            key=lambda item: (
                bool(getattr(item[1], "forced", False)),
                float(getattr(item[1], "benefit_per_byte", float("inf"))),
            ),
            reverse=True,
        )
        effective_byte_cap = (
            self._surrogate_event_byte_cap
            if byte_cap is None
            else max(0, int(byte_cap))
        )
        budgeted_experts: set[int] = set()
        bytes_used = 0
        for expert_idx, decision in eligible:
            candidate_bytes = candidate_byte_estimates[expert_idx]
            if bytes_used + candidate_bytes <= effective_byte_cap:
                budgeted_experts.add(expert_idx)
                bytes_used += candidate_bytes
                continue
            if decision is not None:
                revised_decisions[expert_idx] = replace(
                    decision,
                    accepted=False,
                    forced=False,
                    reason="byte_cap",
                )
            self._surrogate_governor_counters["byte_cap_rejections"] += 1.0

        self._surrogate_publication_wave_index += 1

        accepted_experts: set[int] = set()
        publication_stats: dict[int, object] = {}
        transaction_manifests: dict[int, dict[str, object]] = {}
        for candidate in candidates:
            (
                _row,
                expert_idx,
                candidate_down,
                candidate_up,
                candidate_gain,
                candidate_offset,
                candidate_latent_version,
                decision,
            ) = candidate
            accept = int(expert_idx) in budgeted_experts
            if decision is not None:
                decision = revised_decisions.get(int(expert_idx), decision)
                publication_stats[int(expert_idx)] = decision
            if not accept:
                continue
            from mesh.model.parallax_evolution import (
                align_relu2_factors,
                tensor_checksum,
            )

            surrogate_view = self._surrogates[expert_idx]
            base_tensors = [p for _, p in surrogate_view.named_parameters()]
            previous_surrogate_state = (
                self.snapshot_surrogate_parameters(int(expert_idx))
                if decision is not None and not stage_only
                else None
            )
            base_version = int(self._surr_version_buf[expert_idx])
            base_checksum = tensor_checksum(*base_tensors)
            # Permutation/scale canonicalization preserves the ReLU2 function
            # and is needed only for a compact delta against the published
            # factors. Deferring it until after statistical/FDR/byte admission
            # avoids an O(rank^3) assignment for every rejected candidate.
            candidate_down, candidate_up = align_relu2_factors(
                candidate_down,
                candidate_up,
                self._surr_W_down_buf[expert_idx],
            )
            stored_up = candidate_up
            stored_gain = candidate_gain
            if candidate_gain is not None:
                # gamma * (h @ B) == h @ (B * gamma). Keeping the canonical
                # bank folded lets the hot path alias W_up with no extra HBM
                # cache and leaves only the affine offset for fused scatter.
                stored_up = candidate_up * candidate_gain.unsqueeze(0)
                stored_gain = torch.ones_like(candidate_gain)
            staged_payload = {
                "down_proj.weight": candidate_down.T.detach(),
                "up_proj.weight": stored_up.T.detach(),
            }
            if candidate_gain is not None:
                staged_payload["gain"] = stored_gain.detach()
                staged_payload["offset"] = candidate_offset.detach()
            next_version = base_version + 1
            if stage_only:
                self._pending_surrogate_transaction_payloads[int(expert_idx)] = {
                    name: value.clone() for name, value in staged_payload.items()
                }
                result_tensors = [
                    staged_payload[name]
                    for name, _ in surrogate_view.named_parameters()
                ]
            else:
                self._surr_W_down_buf[expert_idx].copy_(candidate_down)
                self._surr_W_up_buf[expert_idx].copy_(stored_up)
                if candidate_gain is not None:
                    self._surr_gain_buf[expert_idx].copy_(stored_gain)
                    self._surr_offset_buf[expert_idx].copy_(candidate_offset)
                self._surr_version_buf[expert_idx].fill_(next_version)
                self._surr_age_buf[expert_idx].zero_()
                self._surr_latent_version_buf[expert_idx].fill_(
                    candidate_latent_version
                )
                result_tensors = [p for _, p in surrogate_view.named_parameters()]
            accepted_experts.add(int(expert_idx))
            manifest = {
                "layer_index": int(self.moe_idx),
                "expert_id": int(expert_idx),
                "surrogate_rank": int(self._surr_W_down_buf.shape[-1]),
                "latent_version": int(candidate_latent_version),
                "base_version": base_version,
                "version": next_version,
                "base_checksum": base_checksum,
                "result_checksum": tensor_checksum(*result_tensors),
                "rho_s": (
                    1.0 / float(self._inverse_owner_scale)
                    if self._router_score_cv_rho is None
                    else float(self._router_score_cv_rho)
                ),
                "rho_x": float(self._expert_input_vjp_rho),
                "inverse_owner_scale": float(self._inverse_owner_scale),
            }
            if decision is not None:
                health = self._last_surrogate_health_stats.get(int(expert_idx), {})
                manifest.update(
                    {
                        "published_mean_error": float(
                            decision.published_mean_error
                        ),
                        "candidate_mean_error": float(
                            decision.candidate_mean_error
                        ),
                        "bytes_estimate": int(decision.bytes_estimate),
                        "effective_samples": float(decision.effective_samples),
                        "mean_improvement": float(decision.mean_improvement),
                        "lower_confidence_bound": float(
                            decision.lower_confidence_bound
                        ),
                        "publication_reason": str(decision.reason),
                        "calibration_samples": float(
                            health.get("calibration_samples", 0.0)
                        ),
                        "fit_samples": float(health.get("fit_samples", 0.0)),
                        "holdout_samples": float(
                            health.get("holdout_samples", 0.0)
                        ),
                    }
                )
            transaction_manifests[int(expert_idx)] = manifest
            if not stage_only:
                self._surrogate_publication_provenance[int(expert_idx)] = dict(
                    manifest
                )
                if decision is not None:
                    self._record_accepted_publication_governor(
                        int(expert_idx),
                        baseline_error=float(decision.published_mean_error),
                        expected_error=float(decision.candidate_mean_error),
                        payload_bytes=int(decision.bytes_estimate),
                        previous_surrogate_state=previous_surrogate_state,
                    )

        attempted_bytes = sum(candidate_byte_estimates.values())
        accepted_bytes = sum(
            candidate_byte_estimates[expert_idx]
            for expert_idx in accepted_experts
        )
        self._last_surrogate_publication_stats = publication_stats
        self._last_surrogate_transaction_manifests = transaction_manifests
        if accepted_experts and not stage_only:
            self.invalidate_surrogate_cache()
        # Local collective transport can run after this refit wave, or skip a
        # wave while another asynchronous operation is in flight. Preserve
        # every accepted expert manifest until its row is actually exchanged.
        self._pending_surrogate_transaction_manifests.update(transaction_manifests)
        self._last_surrogate_publication_wave_stats = {
            "wave_index": float(self._surrogate_publication_wave_index),
            "candidates": float(len(candidates)),
            "accepted": float(len(accepted_experts)),
            "attempted_bytes": float(attempted_bytes),
            "accepted_bytes": float(accepted_bytes),
            "bytes_avoided": float(max(0, attempted_bytes - accepted_bytes)),
            "byte_cap": float(effective_byte_cap),
            "byte_cap_utilization": float(accepted_bytes)
            / float(max(1, effective_byte_cap)),
        }
        audited = self._surrogate_governor_counters["audited"]
        accepted_total = self._surrogate_governor_counters["accepted_bytes"]
        governor_metrics = dict(self._surrogate_governor_counters)
        # `accepted_bytes` above is the current wave and drives the caller's
        # remaining-byte accounting. Keep the lifetime governor counter under
        # an unambiguous name instead of silently overwriting the wave value.
        governor_metrics["governor_accepted_bytes"] = governor_metrics.pop(
            "accepted_bytes"
        )
        self._last_surrogate_publication_wave_stats.update(
            {
                **governor_metrics,
                "false_publication_rate": (
                    self._surrogate_governor_counters["false_publications"]
                    / max(1.0, audited)
                ),
                "wasted_byte_rate": (
                    self._surrogate_governor_counters["wasted_bytes"]
                    / max(1.0, accepted_total)
                ),
            }
        )
        self._pending_surrogate_publications = []
        return accepted_experts

    def refit_shared_surrogates(self, shared_indices: Optional[set] = None, n_steps: int = 20):
        """Refit shared surrogates from cached x_flat (d_model space)."""
        if self.n_shared_experts == 0:
            return
        if self._cal_cache_x_flat is None or self._shared_surrogates is None:
            return
        # Shared experts operate in the routed latent, a separate shared latent,
        # or d_model space.
        if self.shared_expert_use_routed_latent:
            x_shared = self.latent_down(self._cal_cache_x_flat)
        elif self.shared_latent_dim is not None:
            x_shared = self.shared_latent_down(self._cal_cache_x_flat)
        else:
            x_shared = self._cal_cache_x_flat
        for si, se in enumerate(self.shared_experts):
            if shared_indices is not None and si not in shared_indices:
                continue
            if self._owned_shared is None or si in self._owned_shared:
                continue
            with torch.no_grad():
                targets = se(x_shared)
            self._shared_surrogates[si].fit_from_data(x_shared, targets, n_steps=n_steps)

    def _run_local_expert_fragment(
        self,
        expert_idx: int,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate this composer's authoritative hidden fragment only."""

        if self._expert_fragment_channels is None:
            raise RuntimeError("local expert fragment is not installed")
        expert = self.experts[int(expert_idx)]
        if expert is None or hasattr(expert, "gate_proj"):
            raise RuntimeError("fragment target requires a resident two-matrix expert")
        channels = self._expert_fragment_channels.to(x.device)
        up_weight = expert.up_proj.weight
        down_weight = expert.down_proj.weight
        from mesh.model.ternary_expert import TernaryExpertMLP, TernaryLinear

        if isinstance(expert, TernaryExpertMLP):
            up_weight = TernaryLinear._ternary_quantize(up_weight)
            down_weight = TernaryLinear._ternary_quantize(down_weight)
        up = up_weight.index_select(0, channels)
        down = down_weight.index_select(1, channels)
        return (torch.relu(torch.nn.functional.linear(x, up)).square()) @ down.t()

    def _run_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Run a single expert. Input/output space depends on latent_dim.

        When fp8_pad is enabled, pads the token dimension to a multiple of 16
        for compatibility with FP8 _scaled_mm kernels (which require all dims
        divisible by 16). MoE routing creates variable-size token batches, so
        this padding is necessary for FP8 training with MoE.

        Falls back to surrogate if expert module has been dropped (set to None).
        """
        _offload_state = getattr(self, "_offload_state", None)
        if _offload_state is not None:
            lid = _offload_state.lid_of.get(int(expert_idx))
            if lid is not None:
                # Offloaded expert: exact ternary forward from the int8+alpha
                # stacks (the module's weight Parameters were de-registered at
                # install).  Uploads run on the current stream, so this sees
                # post-boundary weights without explicit synchronization.
                w_up, w_dn = _offload_state.dequant_expert(lid, x.dtype)
                return (torch.relu(x @ w_up.T) ** 2) @ w_dn.T
        expert = self.experts[expert_idx]
        if expert is None:
            # Expert dropped after calibration — use surrogate
            if self._surrogates is not None:
                return self._surrogates[expert_idx](x)
            raise RuntimeError(f"Expert {expert_idx} is None and no surrogate available")
        # Handle cross-device experts (CPU experts with GPU input).
        # Move expert to GPU temporarily (~14MB each), compute on GPU, move back.
        # Much faster than CPU matmuls — GPU compute dominates over the transfer.
        # Note: packed ternary experts use buffers not parameters, so parameters()
        # may be empty — use next(..., None) to handle gracefully.
        first_param = next(expert.parameters(), None)
        if first_param is not None and first_param.device != x.device:
            expert.to(x.device)
            out = expert(x)
            expert.to(first_param.device)
            return out
        if getattr(self, "fp8_pad", False) and x.shape[0] % 16 != 0:
            pad_n = 16 - (x.shape[0] % 16)
            x_padded = torch.nn.functional.pad(x, (0, 0, 0, pad_n))
            return expert(x_padded)[: x.shape[0]]
        return expert(x)

    def _run_expert_with_parameters(
        self,
        expert_idx: int,
        x: torch.Tensor,
        parameters: Mapping[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Run an immutable staged expert candidate without swapping live weights."""

        if parameters is None and self._expert_fragment_refit_active:
            return self._run_local_expert_fragment(expert_idx, x)
        if parameters is None:
            return self._run_expert(expert_idx, x)
        if getattr(self, "_offload_state", None) is not None:
            raise RuntimeError("staged expert overrides do not support offloaded experts")
        expert = self.experts[int(expert_idx)]
        if expert is None:
            raise RuntimeError("staged expert override targets a non-resident expert")
        expected = dict(expert.named_parameters())
        if set(parameters) != set(expected):
            raise ValueError(
                "staged expert parameter layout mismatch: "
                f"missing={sorted(set(expected) - set(parameters))} "
                f"extra={sorted(set(parameters) - set(expected))}"
            )
        override = {
            name: value.to(device=x.device, dtype=expected[name].dtype)
            for name, value in parameters.items()
        }
        if getattr(self, "fp8_pad", False) and x.shape[0] % 16 != 0:
            pad_n = 16 - (x.shape[0] % 16)
            x_padded = torch.nn.functional.pad(x, (0, 0, 0, pad_n))
            return torch.func.functional_call(
                expert,
                override,
                (x_padded,),
                strict=False,
            )[: x.shape[0]]
        return torch.func.functional_call(
            expert,
            override,
            (x,),
            strict=False,
        )

    # ── Expert Parallelism support ──────────────────────────────────

    # Set by trainer when use_expert_parallel=True:
    #   expert_parallel_group: dist.ProcessGroup
    #   _ep_real_expert_ids: list[int]      # real experts owned by this composer
    #   _ep_local_expert_ids: list[int]     # shard resident on this rank
    #   _ep_expert_to_rank_list: list[int]  # global expert ID → EP rank, -1 for surrogate

    def _ensure_ep_luts(self, device: torch.device):
        """Build device lookup tables for expert-parallel routing."""
        if getattr(self, "_ep_expert_to_rank", None) is not None:
            if self._ep_expert_to_rank.device == device:
                return

        rank_list = getattr(self, "_ep_expert_to_rank_list", None)
        real_ids = getattr(self, "_ep_real_expert_ids", None)
        local_ids = getattr(self, "_ep_local_expert_ids", None)
        if rank_list is None or real_ids is None or local_ids is None:
            raise RuntimeError("Expert parallelism is enabled but ownership is not configured")

        self._ep_expert_to_rank = torch.tensor(rank_list, dtype=torch.long, device=device)
        self._ep_is_real_lut = torch.zeros(self.n_routed_experts, dtype=torch.bool, device=device)
        if real_ids:
            self._ep_is_real_lut[torch.tensor(real_ids, dtype=torch.long, device=device)] = True
        self._ep_is_local_lut = torch.zeros(self.n_routed_experts, dtype=torch.bool, device=device)
        if local_ids:
            self._ep_is_local_lut[torch.tensor(local_ids, dtype=torch.long, device=device)] = True
        global_to_dense = getattr(self, "_ep_global_to_dense_list", None)
        dense_to_global = getattr(self, "_ep_dense_to_global_list", None)
        if global_to_dense is not None:
            self._ep_global_to_dense = torch.tensor(
                global_to_dense, dtype=torch.long, device=device
            )
        if dense_to_global is not None:
            self._ep_dense_to_global = torch.tensor(
                dense_to_global, dtype=torch.long, device=device
            )

    def _get_deepep_buffer(
        self,
        group,
        num_max_tokens_per_rank: int,
        hidden: int,
        top_k: int,
    ):
        """Lazily create/reuse a DeepEP V2 ElasticBuffer."""
        if not HAS_DEEP_EP or DeepEPElasticBuffer is None:
            raise RuntimeError("DeepEP ElasticBuffer is not available")

        use_fp8 = bool(getattr(self, "_ep_deepep_use_fp8_dispatch", False))
        current = getattr(self, "_ep_deepep_buffer", None)
        if (
            current is not None
            and current.group == group
            and current.num_max_tokens_per_rank >= num_max_tokens_per_rank
            and getattr(current, "_mesh_hidden", hidden) == hidden
            and getattr(current, "_mesh_top_k", top_k) == top_k
            and getattr(current, "_mesh_use_fp8", use_fp8) == use_fp8
        ):
            return current

        buffer = DeepEPElasticBuffer(
            group,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_topk=top_k,
            use_fp8_dispatch=use_fp8,
            prefer_overlap_with_compute=True,
        )
        buffer._mesh_hidden = hidden
        buffer._mesh_top_k = top_k
        buffer._mesh_use_fp8 = use_fp8
        self._ep_deepep_buffer = buffer
        return buffer

    def _forward_surrogates_only(
        self,
        expert_input: torch.Tensor,
        flat_eids: torch.Tensor,
        flat_tids: torch.Tensor,
        flat_weights: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run only surrogate assignments for the hybrid EP path."""
        routed_out = torch.zeros_like(expert_input)
        if positions.numel() == 0 or self._surrogates is None:
            return routed_out
        (
            surr_W_down_cache,
            surr_W_up_cache,
            _surr_gain_cache,
            surr_offset_cache,
        ) = self._surrogate_weight_cache_snapshot(expert_input.device)

        surr_eids = flat_eids[positions]
        surr_tids = flat_tids[positions]
        surr_wts = flat_weights[positions]

        _surr_mode = os.environ.get("MESH_SURROGATE_FORWARD_MODE", "triton").lower()
        if _surr_mode == "triton" and self._detach_routed:
            from mesh.model.triton_surrogate import surrogate_forward

            out = surrogate_forward(
                expert_input,
                surr_eids,
                surr_tids,
                surr_wts,
                surr_W_down_cache,
                surr_W_up_cache,
                offset=surr_offset_cache,
                output_dtype=routed_out.dtype,
            )
            if out is not None:
                return out

        surr_sort = surr_eids.argsort(stable=True)
        s_eids = surr_eids[surr_sort]
        s_tids = surr_tids[surr_sort]
        s_wts = surr_wts[surr_sort]

        changes = torch.where(s_eids[1:] != s_eids[:-1])[0] + 1
        g_starts = torch.cat([s_eids.new_zeros(1), changes])
        g_ends = torch.cat([changes, torch.tensor([s_eids.shape[0]], device=s_eids.device)])
        n_groups = g_starts.shape[0]
        g_eids = s_eids[g_starts]

        starts_cpu = g_starts.tolist()
        ends_cpu = g_ends.tolist()
        chunk = 256
        d = expert_input.shape[1]
        for c_start in range(0, n_groups, chunk):
            c_end = min(c_start + chunk, n_groups)
            a_start = starts_cpu[c_start]
            a_end = ends_cpu[c_end - 1]
            c_n = c_end - c_start

            c_tids = s_tids[a_start:a_end]
            c_wts = s_wts[a_start:a_end]
            c_g_starts = g_starts[c_start:c_end] - a_start
            c_g_ends = g_ends[c_start:c_end] - a_start
            c_g_eids = g_eids[c_start:c_end]
            c_sizes = c_g_ends - c_g_starts
            c_max_g = int(c_sizes.max())

            c_len = a_end - a_start
            c_group_idx = torch.zeros(c_len, dtype=torch.long, device=expert_input.device)
            if c_n > 1:
                c_group_idx[c_g_starts[1:]] = 1
            c_group_idx = c_group_idx.cumsum(0)
            c_within_pos = (
                torch.arange(c_len, device=expert_input.device) - c_g_starts[c_group_idx]
            )

            grad_context = torch.no_grad() if self._detach_routed else contextlib.nullcontext()
            with grad_context:
                padded_x = torch.zeros(
                    c_n,
                    c_max_g,
                    d,
                    dtype=expert_input.dtype,
                    device=expert_input.device,
                )
                padded_x[c_group_idx, c_within_pos] = expert_input[c_tids]
                W_down = surr_W_down_cache[c_g_eids]
                W_up = surr_W_up_cache[c_g_eids]
                h = torch.relu(torch.bmm(padded_x, W_down)) ** 2
                padded_out = torch.bmm(h, W_up)
                if surr_offset_cache is not None:
                    padded_out = padded_out + surr_offset_cache[
                        c_g_eids
                    ].unsqueeze(1)
                out = padded_out[c_group_idx, c_within_pos]
            routed_out = routed_out.index_add(
                0, c_tids, out * c_wts.unsqueeze(1).to(out.dtype)
            )

        return routed_out

    def _forward_ep_nccl_real(
        self,
        expert_input: torch.Tensor,
        real_expert_ids: torch.Tensor,
        real_token_ids: torch.Tensor,
        real_weights: torch.Tensor,
        ep_group,
        *,
        input_grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return token output and assignment-aligned real EP outputs."""
        world_size = dist.get_world_size(ep_group)
        dest_rank = self._ep_expert_to_rank[real_expert_ids]
        sort_order = dest_rank.argsort(stable=True)
        sorted_expert_ids = real_expert_ids[sort_order]
        sorted_token_ids = real_token_ids[sort_order]
        sorted_weights = real_weights[sort_order]
        sorted_dest = dest_rank[sort_order]

        send_counts = torch.zeros(world_size, dtype=torch.long, device=expert_input.device)
        for r in range(world_size):
            send_counts[r] = (sorted_dest == r).sum()
        send_splits = send_counts.tolist()

        recv_counts = torch.zeros_like(send_counts)
        dist.all_to_all_single(
            recv_counts,
            send_counts,
            group=ep_group,
        )
        recv_splits = recv_counts.tolist()

        sorted_tokens = scale_input_gradient(
            expert_input[sorted_token_ids],
            float(input_grad_scale),
        )
        recv_tokens = _AllToAll.apply(
            sorted_tokens.contiguous(),
            recv_splits,
            send_splits,
            ep_group,
        )

        recv_expert_ids = torch.empty(
            sum(recv_splits), dtype=sorted_expert_ids.dtype, device=expert_input.device
        )
        dist.all_to_all_single(
            recv_expert_ids,
            sorted_expert_ids.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=ep_group,
        )

        n_recv = recv_tokens.shape[0]
        local_out = torch.zeros_like(recv_tokens)
        if n_recv > 0:
            offload_state = getattr(self, "_offload_state", None)
            use_deepgemm = getattr(self, "use_deepgemm", False) and HAS_DEEPGEMM
            if offload_state is not None:
                from mesh.model.moe_offload import offloaded_assignments_forward

                local_ids = offload_state.g2l[recv_expert_ids]
                if bool((local_ids < 0).any()):
                    raise RuntimeError(
                        "exact EP eval routed an expert to a rank without its offload stack"
                    )
                local_out = offloaded_assignments_forward(
                    offload_state,
                    recv_tokens,
                    recv_expert_ids,
                    torch.arange(n_recv, dtype=torch.long, device=recv_tokens.device),
                    torch.ones(n_recv, dtype=real_weights.dtype, device=recv_tokens.device),
                    assume_all_local=True,
                )
            elif use_deepgemm:
                cache = getattr(self, "_deepgemm_cache", None)
                if cache is None:
                    cache = DeepGEMMExpertCache()
                    self._deepgemm_cache = cache
                if self._d2h_stream is not None and self._d2h_staging_up is None:
                    local_ids = list(getattr(self, "_ep_local_expert_ids", []))
                    e0 = next(
                        (self.experts[eid] for eid in local_ids if self.experts[eid] is not None),
                        None,
                    )
                    if e0 is not None:
                        d_in = e0.up_proj.in_features
                        hidden = e0.up_proj.out_features
                        n_local = len(local_ids)
                        self._d2h_staging_up = torch.zeros(
                            n_local,
                            d_in,
                            hidden,
                            dtype=torch.bfloat16,
                            device=expert_input.device,
                        )
                        self._d2h_staging_down = torch.zeros(
                            n_local,
                            hidden,
                            d_in,
                            dtype=torch.bfloat16,
                            device=expert_input.device,
                        )
                        self._owned_expert_ids = local_ids
                cache.swap_if_ready(
                    release_pending=os.environ.get("MESH_DEEPGEMM_ROLLING_CACHE", "0").lower()
                    in ("1", "true", "yes", "on")
                )
                if not cache.valid:
                    owned_mask_list = [False] * self.n_routed_experts
                    for eid in getattr(self, "_ep_local_expert_ids", []):
                        owned_mask_list[eid] = True
                    cache.update(
                        self.experts,
                        self.n_routed_experts,
                        owned_mask=owned_mask_list,
                    )
                local_out = deepgemm_owned_forward(
                    recv_tokens,
                    recv_expert_ids,
                    torch.arange(n_recv, dtype=torch.long, device=expert_input.device),
                    torch.ones(n_recv, dtype=real_weights.dtype, device=expert_input.device),
                    cache,
                    self._d2h_staging_up,
                    self._d2h_staging_down,
                    self._d2h_stream,
                    self._d2h_event,
                    self._d2h_staging_dirty,
                    getattr(self, "_ep_local_expert_ids", None),
                )
            else:
                for eid in getattr(self, "_ep_local_expert_ids", []):
                    mask = recv_expert_ids == eid
                    if not mask.any():
                        continue
                    token_idx = mask.nonzero(as_tuple=True)[0]
                    local_out[token_idx] = self._run_expert(eid, recv_tokens[token_idx])

        routed_gathered = _AllToAll.apply(
            local_out.contiguous(),
            send_splits,
            recv_splits,
            ep_group,
        )

        inverse_order = torch.empty_like(sort_order)
        inverse_order[sort_order] = torch.arange(len(sort_order), device=expert_input.device)
        unsorted_output = routed_gathered[inverse_order]
        unsorted_weights = sorted_weights[inverse_order]
        weighted_output = unsorted_output * unsorted_weights.unsqueeze(-1).to(unsorted_output.dtype)
        routed_out = torch.zeros_like(expert_input)
        routed_out.index_add_(0, real_token_ids, weighted_output)
        return routed_out, unsorted_output

    def _apply_latent_shared_mixer(
        self,
        routed_out: torch.Tensor,
        batch: int,
        seq_len: int,
    ) -> torch.Tensor:
        if self.latent_shared_mixer is None:
            return routed_out
        if self.latent_dim is None:
            return routed_out
        latent_seq = routed_out.reshape(batch, seq_len, self.latent_dim)
        mixed_seq = self.latent_shared_mixer(latent_seq)
        delta = mixed_seq - latent_seq
        gate = torch.sigmoid(self.latent_shared_gate).to(dtype=delta.dtype, device=delta.device)
        return (latent_seq + gate * delta).reshape_as(routed_out)

    def _merge_expert_family_cores(
        self,
        private_residual_out: torch.Tensor,
        expert_input: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Add the exact shared family function to the private residual mixture."""

        if self.n_expert_families == 0:
            return private_residual_out

        family_ids = torch.div(
            indices,
            self.expert_family_core_lanes,
            rounding_mode="floor",
        )
        family_mass = torch.zeros(
            indices.shape[0],
            self.n_expert_families,
            dtype=weights.dtype,
            device=weights.device,
        ).scatter_add(1, family_ids, weights)

        # The proxy's top-k covers nearly every family, so two dense GEMMs avoid
        # dynamic gather/scatter overhead. Production has many more families than
        # selected experts; reuse the selected-assignment grouped MoE kernel there
        # so core work remains O(top-k), not O(number of families).
        dense_family_coverage = self.n_expert_families <= indices.shape[1]
        bf16_training = expert_input.dtype == torch.bfloat16
        if (
            not dense_family_coverage
            and not self._expert_family_core_use_swiglu
            and bf16_training
        ):
            from mesh.model.moe_grouped import grouped_bmm_moe_forward

            core_out = grouped_bmm_moe_forward(
                expert_input,
                family_ids,
                weights,
                self.expert_family_cores,
                self.n_expert_families,
                ternary=False,
                chunk_size=max(
                    1,
                    int(os.environ.get("MESH_EXPERT_FAMILY_CORE_GROUPED_CHUNK", "8")),
                ),
            )
        else:
            up_weight = torch.cat(
                [core.up_proj.weight for core in self.expert_family_cores],
                dim=0,
            )
            hidden = torch.nn.functional.linear(expert_input, up_weight).reshape(
                expert_input.shape[0],
                self.n_expert_families,
                self.expert_family_core_intermediate_size,
            )
            if self._expert_family_core_use_swiglu:
                gate_weight = torch.cat(
                    [core.gate_proj.weight for core in self.expert_family_cores],
                    dim=0,
                )
                gate = torch.nn.functional.linear(
                    expert_input,
                    gate_weight,
                ).reshape_as(hidden)
                hidden = torch.nn.functional.silu(gate) * hidden
            else:
                hidden = torch.relu(hidden).square()
            hidden = hidden * family_mass.unsqueeze(-1).to(dtype=hidden.dtype)
            down_weight = torch.cat(
                [core.down_proj.weight for core in self.expert_family_cores],
                dim=1,
            )
            core_out = torch.nn.functional.linear(
                hidden.flatten(start_dim=1),
                down_weight,
            )

        private_scaled = private_residual_out * self._expert_private_residual_scale
        core_scaled = core_out * self._expert_family_core_scale
        merged = private_scaled + core_scaled

        with torch.no_grad():
            def _rms(value: torch.Tensor) -> torch.Tensor:
                return value.detach().square().mean(dtype=torch.float32).sqrt()

            private_raw_rms = _rms(private_residual_out)
            private_scaled_rms = _rms(private_scaled)
            core_raw_rms = _rms(core_out)
            core_scaled_rms = _rms(core_scaled)
            merged_rms = _rms(merged)
            private_energy = private_scaled.detach().square().sum(dtype=torch.float32)
            core_energy = core_scaled.detach().square().sum(dtype=torch.float32)
            denominator = (private_energy * core_energy).sqrt()
            core_private_dot = (private_scaled.detach() * core_scaled.detach()).sum(
                dtype=torch.float32
            )
            self._last_expert_family_core_stats = {
                "gamma": merged_rms.new_tensor(self.expert_family_core_gamma),
                "family_count": merged_rms.new_tensor(self.n_expert_families),
                "lanes": merged_rms.new_tensor(self.expert_family_core_lanes),
                "distinct_families_per_token": (
                    family_mass.detach().ne(0).float().sum(dim=1).mean()
                ),
                "private_raw_rms": private_raw_rms,
                "private_scaled_rms": private_scaled_rms,
                "core_raw_rms": core_raw_rms,
                "core_scaled_rms": core_scaled_rms,
                "core_to_private_scaled_rms": (
                    core_scaled_rms / private_scaled_rms.clamp_min(1e-12)
                ),
                "core_private_cosine": torch.where(
                    denominator > 0,
                    core_private_dot / denominator.clamp_min(1e-12),
                    denominator.new_zeros(()),
                ),
                "merged_rms": merged_rms,
            }
        return merged

    def _shared_expert_input(
        self,
        x_flat: torch.Tensor,
        x_latent: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.shared_expert_use_routed_latent:
            if x_latent is None:
                raise RuntimeError("shared routed-latent input is unavailable")
            return x_latent
        if self.shared_latent_dim is not None:
            return self.shared_latent_down(x_flat)
        return x_flat

    def _forward_shared_experts(self, x_shared: torch.Tensor) -> torch.Tensor:
        use_surrogates = self._shared_surrogates is not None and not self._anchor_exact
        if use_surrogates:
            return self._forward_shared_with_surrogates(x_shared)
        shared_out = torch.zeros_like(x_shared)
        for shared_expert in self.shared_experts:
            shared_out = shared_out + shared_expert(x_shared)
        if self.n_shared_experts > 1:
            shared_out = shared_out / self.n_shared_experts
        return shared_out

    def _merge_routed_latent_shared(
        self,
        routed_out: torch.Tensor,
        shared_out: torch.Tensor,
    ) -> torch.Tensor:
        shared_scaled = shared_out * self.shared_expert_output_scale
        merged = routed_out + shared_scaled
        with torch.no_grad():
            routed_fp32 = routed_out.detach().float()
            shared_raw_fp32 = shared_out.detach().float()
            shared_fp32 = shared_scaled.detach().float()
            merged_fp32 = merged.detach().float()
            routed_rms = routed_fp32.square().mean().sqrt()
            shared_rms = shared_fp32.square().mean().sqrt()
            denominator = routed_fp32.norm() * shared_fp32.norm()
            self._last_shared_expert_stats = {
                "output_scale": routed_rms.new_tensor(
                    self.shared_expert_output_scale
                ),
                "routed_rms": routed_rms,
                "shared_raw_rms": shared_raw_fp32.square().mean().sqrt(),
                "shared_rms": shared_rms,
                "shared_to_routed_rms": shared_rms / routed_rms.clamp_min(1e-12),
                "routed_shared_cosine": torch.where(
                    denominator > 0,
                    (routed_fp32 * shared_fp32).sum()
                    / denominator.clamp_min(1e-12),
                    denominator.new_zeros(()),
                ),
                "merged_rms": merged_fp32.square().mean().sqrt(),
            }
        return merged

    def _forward_impl_ep(
        self,
        x: torch.Tensor,
        record_load: bool = False,
        token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hybrid EP forward: all-to-all real experts, local surrogate fallback."""
        residual = x
        x = self.norm(x)

        batch, seq_len, d = x.shape
        x_flat = x.reshape(-1, d)
        n_tokens = x_flat.shape[0]

        # LatentMoE projections (if applicable)
        if self.latent_dim is not None:
            x_latent = self.latent_down(x_flat)
        else:
            x_latent = None
        router_input = (
            x_flat
            if self.router_input_source == "prelatent"
            else (x_latent if x_latent is not None else x_flat)
        )

        # Route — all GPUs compute full routing (replicated input)
        owned_router_mask = self._owned_router_mask(router_input.device)
        indices, weights, _logits = self.router(
            router_input,
            record_load=record_load,
            owned_expert_mask=owned_router_mask,
            min_owned_selections=(
                self.router_min_owned_selections
                if owned_router_mask is not None
                else 0
            ),
            token_ids=token_ids,
        )
        capture_route_snapshot = record_load and self._owned_experts is not None
        if capture_route_snapshot or self._capture_router_mass_penalty:
            self._last_router_indices = indices.detach()
        if self._capture_router_mass_penalty:
            self._last_router_weights = weights
        elif capture_route_snapshot:
            self._last_router_weights = weights.detach()

        expert_input = x_latent if x_latent is not None else x_flat

        ep_group = self.expert_parallel_group
        dist.get_world_size(ep_group)
        top_k = indices.shape[1]
        self._ensure_ep_luts(x.device)

        # Flatten top-k assignments: each token appears once per selected expert
        flat_expert_ids = indices.reshape(-1)  # (n_tokens * top_k,)
        flat_weights = weights.reshape(-1)
        flat_token_ids = (
            torch.arange(n_tokens, device=x.device).unsqueeze(1).expand_as(indices).reshape(-1)
        )

        routed_out = torch.zeros_like(expert_input)

        real_mask = self._ep_is_real_lut[flat_expert_ids]
        real_pos = real_mask.nonzero(as_tuple=True)[0]
        surr_pos = (~real_mask).nonzero(as_tuple=True)[0]
        use_evolved_semantics = bool(
            self._surrogates is not None
            and not self._anchor_exact
            and (
                self._surrogate_affine
                or self._router_score_cv_rho is not None
                or self._expert_input_vjp_mode != "detached"
            )
        )
        real_coefficients = None
        surrogate_coefficients = None
        if use_evolved_semantics:
            from mesh.model.parallax_evolution import input_vjp_coefficients

            real_coefficients, surrogate_coefficients = input_vjp_coefficients(
                real_mask,
                mode=self._expert_input_vjp_mode,
                rho_x=self._expert_input_vjp_rho,
                inverse_owner_scale=self._inverse_owner_scale,
                owned_scale=self._owned_input_grad_scale,
            )
        real_assignment_outputs = None

        if real_pos.numel() > 0:
            real_expert_ids = flat_expert_ids[real_pos]
            real_token_ids = flat_token_ids[real_pos]
            real_weights = flat_weights[real_pos]

            if use_evolved_semantics:
                real_scale = float(real_coefficients[real_pos[0]])
                real_routed, real_assignment_outputs = self._forward_ep_nccl_real(
                    expert_input,
                    real_expert_ids,
                    real_token_ids,
                    real_weights,
                    ep_group,
                    input_grad_scale=real_scale,
                )
                routed_out = routed_out + real_routed
            elif getattr(self, "_ep_transport", "nccl") == "deepep":
                if bool(getattr(self, "_ep_deepep_use_fp8_dispatch", False)):
                    raise RuntimeError(
                        "DeepEP FP8 dispatch is not wired into BF16 expert compute yet"
                    )
                if self._ep_global_to_dense is None or self._ep_dense_to_global is None:
                    raise RuntimeError("DeepEP EP requires dense expert mapping")

                topk_dense = torch.full_like(indices, -1)
                dense_real_ids = self._ep_global_to_dense[real_expert_ids]
                topk_dense.reshape(-1)[real_pos] = dense_real_ids

                ep_buffer = self._get_deepep_buffer(
                    ep_group,
                    num_max_tokens_per_rank=n_tokens,
                    hidden=expert_input.shape[1],
                    top_k=top_k,
                )
                recv_tokens, recv_dense_ids, recv_weights = _DeepEPDispatch.apply(
                    expert_input.contiguous(),
                    topk_dense.contiguous(),
                    weights.contiguous(),
                    ep_buffer,
                    len(getattr(self, "_ep_dense_to_global_list", [])),
                    n_tokens,
                    int(getattr(self, "_ep_deepep_expert_alignment", 1)),
                )
                handle = ep_buffer._mesh_last_handle
                if recv_dense_ids.ndim > 1:
                    recv_dense_ids = recv_dense_ids.reshape(-1)
                if recv_weights is not None and recv_weights.ndim > 1:
                    recv_weights = recv_weights.reshape(-1)

                recv_global_ids = self._ep_dense_to_global[recv_dense_ids.long()]
                local_out = torch.zeros_like(recv_tokens)
                if recv_tokens.shape[0] > 0:
                    use_deepgemm = getattr(self, "use_deepgemm", False) and HAS_DEEPGEMM
                    if use_deepgemm:
                        cache = getattr(self, "_deepgemm_cache", None)
                        if cache is None:
                            cache = DeepGEMMExpertCache()
                            self._deepgemm_cache = cache
                        cache.swap_if_ready(
                            release_pending=os.environ.get(
                                "MESH_DEEPGEMM_ROLLING_CACHE", "0"
                            ).lower()
                            in ("1", "true", "yes", "on")
                        )
                        if not cache.valid:
                            owned_mask_list = [False] * self.n_routed_experts
                            for eid in getattr(self, "_ep_local_expert_ids", []):
                                owned_mask_list[eid] = True
                            cache.update(
                                self.experts,
                                self.n_routed_experts,
                                owned_mask=owned_mask_list,
                            )
                        local_out = deepgemm_owned_forward(
                            recv_tokens,
                            recv_global_ids,
                            torch.arange(recv_tokens.shape[0], dtype=torch.long, device=x.device),
                            torch.ones(
                                recv_tokens.shape[0],
                                dtype=weights.dtype,
                                device=x.device,
                            ),
                            cache,
                            self._d2h_staging_up,
                            self._d2h_staging_down,
                            self._d2h_stream,
                            self._d2h_event,
                            self._d2h_staging_dirty,
                            getattr(self, "_ep_local_expert_ids", None),
                        )
                    else:
                        for eid in getattr(self, "_ep_local_expert_ids", []):
                            mask = recv_global_ids == eid
                            if not mask.any():
                                continue
                            token_idx = mask.nonzero(as_tuple=True)[0]
                            local_out[token_idx] = self._run_expert(eid, recv_tokens[token_idx])
                if recv_weights is not None:
                    local_out = local_out * recv_weights.unsqueeze(1).to(local_out.dtype)
                routed_out = routed_out + _DeepEPCombine.apply(
                    local_out.contiguous(), ep_buffer, handle
                )
            else:
                real_routed, _ = self._forward_ep_nccl_real(
                    expert_input,
                    real_expert_ids,
                    real_token_ids,
                    real_weights,
                    ep_group,
                )
                routed_out = routed_out + real_routed

        if surr_pos.numel() > 0:
            if use_evolved_semantics:
                remote_coefficients = surrogate_coefficients.index_select(
                    0,
                    surr_pos,
                )
                routed_out = routed_out + self._surrogate_weighted_output(
                    expert_input,
                    flat_expert_ids,
                    flat_token_ids,
                    flat_weights,
                    surr_pos,
                    enable_input_grad=bool((remote_coefficients != 0).any()),
                    input_vjp_coefficients=surrogate_coefficients,
                )
            else:
                routed_out = routed_out + self._forward_surrogates_only(
                    expert_input,
                    flat_expert_ids,
                    flat_token_ids,
                    flat_weights,
                    surr_pos,
                )

        if use_evolved_semantics and real_pos.numel() > 0:
            from mesh.model.parallax_evolution import (
                owner_residual_router_correction,
            )

            rho_s = self._router_score_cv_rho
            if rho_s is None:
                rho_s = 1.0 / float(self._inverse_owner_scale)
            correction_scale = (
                float(rho_s) * float(self._inverse_owner_scale) - 1.0
            )
            needs_router_correction = not math.isclose(
                correction_scale, 0.0, rel_tol=0.0, abs_tol=1e-12
            )
            audit_cap = max(
                0,
                int(os.environ.get("MESH_EVOLVED_OWNER_AUDIT_ASSIGNMENTS", "0")),
            )
            audit_pos = real_pos
            audit_real = real_assignment_outputs.detach()
            if not needs_router_correction and audit_cap > 0 and real_pos.numel() > audit_cap:
                stride = (real_pos.numel() + audit_cap - 1) // audit_cap
                audit_local = torch.arange(
                    0, real_pos.numel(), stride, device=x.device
                )[:audit_cap]
                audit_pos = real_pos.index_select(0, audit_local)
                audit_real = audit_real.index_select(0, audit_local)
            if needs_router_correction or audit_cap > 0:
                published_owned = self._surrogate_assignment_outputs(
                    expert_input,
                    flat_expert_ids.index_select(0, audit_pos),
                    flat_token_ids.index_select(0, audit_pos),
                    enable_input_grad=False,
                )
                owner_residual_values = audit_real - published_owned.detach()
            else:
                owner_residual_values = expert_input.new_empty(
                    (0, expert_input.shape[-1])
                )

            owner_surrogate_coefficients = surrogate_coefficients.index_select(
                0,
                real_pos,
            )
            owner_vjp_local_pos = (owner_surrogate_coefficients != 0).nonzero(
                as_tuple=True
            )[0]
            if owner_vjp_local_pos.numel() > 0:
                owner_vjp_pos = real_pos.index_select(0, owner_vjp_local_pos)
                surrogate_vjp = self._surrogate_weighted_output(
                    expert_input,
                    flat_expert_ids,
                    flat_token_ids,
                    flat_weights.detach()
                    * surrogate_coefficients.to(flat_weights.dtype),
                    owner_vjp_pos,
                    enable_input_grad=True,
                )
                routed_out = routed_out + surrogate_vjp - surrogate_vjp.detach()

            if needs_router_correction:
                routed_out = routed_out + owner_residual_router_correction(
                    weights,
                    owner_residual_values,
                    real_pos,
                    rho_s=float(rho_s),
                    inverse_owner_scale=float(self._inverse_owner_scale),
                )

            with torch.no_grad():
                owner_mask = real_mask.reshape(n_tokens, top_k)
                common_stats = {
                    "owner_assignment_fraction": real_mask.float().mean(),
                    "owner_gate_mass": (
                        weights.detach().float() * owner_mask.float()
                    ).sum(dim=-1).mean(),
                    "input_exact_gate_mass": (
                        flat_weights.detach().float()
                        * real_coefficients.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_gate_mass": (
                        flat_weights.detach().float()
                        * surrogate_coefficients.float()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "input_surrogate_abs_gate_mass": (
                        flat_weights.detach().float()
                        * surrogate_coefficients.float().abs()
                    ).reshape(n_tokens, top_k).sum(dim=-1).mean(),
                    "router_rho_s": torch.tensor(float(rho_s), device=x.device),
                    "input_rho_x": torch.tensor(
                        float(self._expert_input_vjp_rho),
                        device=x.device,
                    ),
                    "owner_audit_assignments": torch.tensor(
                        float(audit_pos.numel())
                        if owner_residual_values.numel() > 0
                        else 0.0,
                        device=x.device,
                    ),
                }
                if owner_residual_values.numel() > 0:
                    residual_stats = owner_residual_values.float()
                    real = audit_real.float()
                    residual_mean = residual_stats.mean(dim=0)
                    common_stats.update(
                        {
                            "owner_forward_mse": residual_stats.square().mean(),
                            "owner_forward_relative_mse": residual_stats.square().mean()
                            / real.square().mean().clamp_min(1e-12),
                            "owner_residual_mean_norm": residual_mean.norm(),
                            "owner_residual_rms": residual_stats.square().mean().sqrt(),
                        }
                    )
                self._last_evolved_surrogate_stats = common_stats
        elif use_evolved_semantics:
            self._last_evolved_surrogate_stats = {}

        if (
            self.training
            and not _mesh_is_recompute()
            and self._expert_gradient_bridge is not None
        ):
            self._expert_gradient_bridge.capture_forward(
                expert_input,
                indices,
                weights,
                routed_out,
            )
        if (
            self.training
            and not _mesh_is_recompute()
            and self._expert_shadow_backflow is not None
        ):
            self._expert_shadow_backflow.capture_forward(
                expert_input,
                indices,
                weights,
                routed_out,
            )
        if self.training and not _mesh_is_recompute() and self._cal_capture_enabled:
            self.append_calibration_sample(
                expert_input,
                indices,
                weights,
                _logits.gather(1, indices),
                routed_out,
                router_input=router_input,
                full_logits=_logits,
            )

        # Surrogates and expert FAA model only the owner-private residual.
        # Merge the exact replicated family function afterward so it remains
        # an ordinary globally synchronized parameter family with an exact VJP.
        routed_out = self._merge_expert_family_cores(
            routed_out,
            expert_input,
            indices,
            weights,
        )

        # A same-coordinate shared expert joins the routed branch before the
        # single latent_up projection. This is the cheap Stable-LatentMoE-style
        # path: no duplicate d_model <-> latent projections.
        if self.n_shared_experts > 0 and self.shared_expert_use_routed_latent:
            x_shared = self._shared_expert_input(x_flat, x_latent)
            shared_out_raw = self._forward_shared_experts(x_shared)
            routed_out = self._merge_routed_latent_shared(routed_out, shared_out_raw)

        # Project back from latent if needed
        if self.latent_dim is not None:
            routed_out = self._apply_latent_shared_mixer(routed_out, batch, seq_len)
            routed_out = self.latent_up(routed_out)

        # Legacy shared experts join in d_model after their optional private
        # latent projection pair.
        if self.n_shared_experts > 0 and not self.shared_expert_use_routed_latent:
            x_shared = self._shared_expert_input(x_flat, x_latent)
            shared_out_raw = self._forward_shared_experts(x_shared)
            if self.shared_latent_dim is not None:
                shared_out = self.shared_latent_up(shared_out_raw)
            else:
                shared_out = shared_out_raw
            output = routed_out + shared_out * self.shared_expert_output_scale
        else:
            output = routed_out
        return residual + output.reshape(batch, seq_len, d)

    def _resolve_hash_token_ids(
        self, x: torch.Tensor, token_ids: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Token ids for hash selection (None for the other modes)."""
        if not self._hash_routed:
            return token_ids
        ids = token_ids
        if ids is None:
            ids = _hash_token_context()
        if ids is None and _mesh_is_recompute():
            ids = self._hash_last_token_ids
        if ids is None:
            raise RuntimeError(
                "hash-routed MoE layer received no token ids: call the model "
                "through MeshModel.forward/forward_hidden (sets the token "
                "context) or pass token_ids= to MoELayer.forward"
            )
        if ids.dim() >= 2:
            expected = tuple(x.shape[:-1])
            if tuple(ids.shape) != expected:
                raise ValueError(
                    f"token_ids shape {tuple(ids.shape)} != activations {expected}"
                )
        elif ids.numel() != x.shape[0] * x.shape[1]:
            raise ValueError(
                f"token_ids has {ids.numel()} ids for {x.shape[0] * x.shape[1]} tokens"
            )
        ids = ids.detach()
        if not _mesh_is_recompute():
            self._hash_last_token_ids = ids
        return ids

    def forward(
        self,
        x: torch.Tensor,
        record_load: bool = False,
        token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with routing and shared experts.

        Args:
            x: (batch, seq_len, d_model)
            record_load: If True, update router load counts even in eval mode.
            token_ids: (batch, seq_len) input ids; only hash selection reads
                them (falls back to the per-forward token context).

        Returns:
            (batch, seq_len, d_model)
        """
        token_ids = self._resolve_hash_token_ids(x, token_ids)
        # Expert Parallelism path
        if getattr(self, "expert_parallel_group", None) is not None:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                call_count = [0]

                def _ckpt_ep_fn(x, record_load, token_ids):
                    call_count[0] += 1
                    if call_count[0] > 1:
                        saved = self._cal_capture_enabled
                        self._cal_capture_enabled = False
                        try:
                            return self._forward_impl_ep(x, record_load, token_ids)
                        finally:
                            self._cal_capture_enabled = saved
                    return self._forward_impl_ep(x, record_load, token_ids)

                return torch.utils.checkpoint.checkpoint(
                    _ckpt_ep_fn,
                    x,
                    record_load,
                    token_ids,
                    use_reentrant=False,
                )
            return self._forward_impl_ep(x, record_load, token_ids)

        if getattr(self, "gradient_checkpointing", False) and self.training:
            # checkpoint(use_reentrant=False) runs fn once in forward, then re-runs
            # during backward for recompute. We want to capture calibration data only
            # on the forward pass, not the recompute. Use a counter to detect recompute.
            call_count = [0]

            def _ckpt_fn(x, record_load, token_ids):
                call_count[0] += 1
                if call_count[0] > 1:
                    # Recompute pass — suppress capture
                    saved = self._cal_capture_enabled
                    self._cal_capture_enabled = False
                    try:
                        return self._forward_impl(x, record_load, token_ids)
                    finally:
                        self._cal_capture_enabled = saved
                return self._forward_impl(x, record_load, token_ids)

            return torch.utils.checkpoint.checkpoint(
                _ckpt_fn,
                x,
                record_load,
                token_ids,
                use_reentrant=False,
            )
        return self._forward_impl(x, record_load, token_ids)

    def _forward_impl(
        self,
        x: torch.Tensor,
        record_load: bool = False,
        token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Core forward logic (extracted for gradient checkpointing support)."""
        residual = x
        x = self.norm(x)

        batch, seq_len, d = x.shape
        x_flat = x.reshape(-1, d)

        # LatentMoE: project to latent space for routing + experts.
        if self.latent_dim is not None:
            x_latent = self.latent_down(x_flat)
        else:
            x_latent = None
        router_input = (
            x_flat
            if self.router_input_source == "prelatent"
            else (x_latent if x_latent is not None else x_flat)
        )

        # Route tokens to experts.
        _prof = (
            self._profile_experts and router_input.is_cuda
            if hasattr(self, "_profile_experts")
            else False
        )
        if _prof:
            _evt_router_start = torch.cuda.Event(enable_timing=True)
            _evt_router_end = torch.cuda.Event(enable_timing=True)
            _evt_router_start.record()

        owned_router_mask = self._owned_router_mask(router_input.device)
        indices, weights, _logits = self.router(
            router_input,
            record_load=record_load,
            owned_expert_mask=owned_router_mask,
            min_owned_selections=(
                self.router_min_owned_selections
                if owned_router_mask is not None
                else 0
            ),
            token_ids=token_ids,
        )
        capture_route_snapshot = record_load and self._owned_experts is not None
        if capture_route_snapshot or self._capture_router_mass_penalty:
            self._last_router_indices = indices.detach()
        if self._capture_router_mass_penalty:
            self._last_router_weights = weights
        elif capture_route_snapshot:
            self._last_router_weights = weights.detach()

        if _prof:
            _evt_router_end.record()

        # Expert input is latent or full depending on mode.
        expert_input = x_latent if x_latent is not None else x_flat

        if _prof:
            _evt_dispatch_start = torch.cuda.Event(enable_timing=True)
            _evt_dispatch_end = torch.cuda.Event(enable_timing=True)
            _evt_dispatch_start.record()

        # Compute routed expert outputs.
        # Multi-composer surrogate path: use surrogates for non-owned experts
        use_surrogates = self._surrogates is not None and not self._anchor_exact
        _offload_state = getattr(self, "_offload_state", None)
        use_mixed_exact_surrogates = (
            self._mixed_exact_experts is not None
            and _offload_state is not None
            and self._surrogates is not None
        )
        use_fragment_surrogates = (
            self._expert_fragment_count > 1
            and self._surrogates is not None
            and not self._anchor_exact
        )
        if use_mixed_exact_surrogates and self._anchor_exact:
            # Canonical evaluation disables LTE heads and forces every routed
            # assignment through the authoritative packed expert bank.
            from mesh.model.moe_offload import offloaded_routed_forward

            routed_out = offloaded_routed_forward(
                self, expert_input, indices, weights
            )
        elif use_mixed_exact_surrogates:
            routed_out = self._forward_with_mixed_exact_surrogates(
                expert_input,
                indices,
                weights,
            )
        elif use_fragment_surrogates:
            routed_out = self._forward_with_fragment_surrogates(
                expert_input,
                indices,
                weights,
            )
        elif _offload_state is not None and self._surrogates is None:
            # MESH_EXPERT_OFFLOAD plain mode (DDP baseline): all routed
            # experts live as int8+alpha stacks; wgrads flow to CPU window
            # accumulators via the offload sink instead of autograd .grad.
            from mesh.model.moe_offload import offloaded_routed_forward

            routed_out = offloaded_routed_forward(self, expert_input, indices, weights)
        elif use_surrogates or (_offload_state is not None and self._surrogates is not None):
            # Surrogate composition (also under anchor-exact when offloaded:
            # owned experts are exact ternary stacks either way, non-owned
            # only exist as surrogates).
            use_evolved_semantics = (
                self._surrogate_affine
                or self._router_score_cv_rho is not None
                or self._expert_input_vjp_mode != "detached"
            )
            if use_evolved_semantics:
                routed_out = self._forward_with_evolved_surrogates(
                    expert_input, indices, weights
                )
            else:
                routed_out = self._forward_with_surrogates(expert_input, indices, weights)
        else:
            routed_out = self._forward_frozen_exact_grouped(expert_input, indices, weights)
            if routed_out is None:
                routed_out = self._forward_trainable_exact_grouped(
                    expert_input,
                    indices,
                    weights,
                )
            use_deepgemm = getattr(self, "use_deepgemm", False) and HAS_DEEPGEMM
            # DeepGEMM trainable path: only for 2-matrix relu² experts
            _use_dg_train = (
                use_deepgemm
                and self.training
                and any(p.requires_grad for p in self.experts[0].parameters())
                and not hasattr(self.experts[0], "gate_proj")  # SwiGLU needs loop path
            )
            if routed_out is not None:
                pass
            elif _use_dg_train:
                from mesh.model.ternary_expert import TernaryExpertMLP

                _ternary = isinstance(self.experts[0], TernaryExpertMLP)
                routed_out = deepgemm_moe_forward_train(
                    expert_input,
                    indices,
                    weights,
                    self.experts,
                    self.n_routed_experts,
                    ternary=_ternary,
                )
            elif use_deepgemm:
                # Frozen/eval path: FP8 grouped GEMM with cached weights.
                if getattr(self, "gradient_checkpointing", False) and self.training:
                    cache = None
                else:
                    cache = getattr(self, "_deepgemm_cache", None)
                    if cache is None:
                        cache = DeepGEMMExpertCache()
                        self._deepgemm_cache = cache
                routed_out = deepgemm_moe_forward(
                    expert_input,
                    indices,
                    weights,
                    self.experts,
                    self.n_routed_experts,
                    cache,
                )
            else:
                # Vectorized per-expert dispatch (fallback for non-H100 or when DeepGEMM unavailable).
                # Single argsort + boundary finding replaces N_experts × (mask + nonzero).
                routed_out = torch.zeros_like(expert_input)
                n_tokens = expert_input.shape[0]
                top_k = indices.shape[1]
                flat_expert_ids = indices.reshape(-1)
                flat_weights = weights.reshape(-1)
                flat_token_ids = (
                    torch.arange(n_tokens, device=expert_input.device)
                    .unsqueeze(1)
                    .expand(-1, top_k)
                    .reshape(-1)
                )
                sort_order = flat_expert_ids.argsort(stable=True)
                sorted_eids = flat_expert_ids[sort_order]
                sorted_tids = flat_token_ids[sort_order]
                sorted_weights = flat_weights[sort_order]
                changes = torch.where(sorted_eids[1:] != sorted_eids[:-1])[0] + 1
                starts = torch.cat([sorted_eids.new_zeros(1), changes])
                ends = torch.cat([changes, torch.tensor([len(sorted_eids)], device=starts.device)])
                group_eids = sorted_eids[starts].tolist()
                _starts_cpu = starts.tolist()
                _ends_cpu = ends.tolist()
                for g_idx, eidx in enumerate(group_eids):
                    s, e = _starts_cpu[g_idx], _ends_cpu[g_idx]
                    ti = sorted_tids[s:e]
                    ew = sorted_weights[s:e]
                    unique_ti, inv = ti.unique(return_inverse=True)
                    expert_output = self._run_expert(eidx, expert_input[unique_ti])
                    per_token_w = torch.zeros(
                        unique_ti.shape[0], 1, device=ew.device, dtype=ew.dtype
                    )
                    per_token_w.scatter_add_(0, inv.unsqueeze(1), ew.unsqueeze(1))
                    routed_out[unique_ti] += expert_output * per_token_w

        # Event health uses the actual downstream covector from this training
        # backward. Capture before latent_up so it shares the expert coordinate
        # system used by real experts and published surrogates.
        if (
            self.training
            and not _mesh_is_recompute()
            and self._expert_gradient_bridge is not None
        ):
            self._expert_gradient_bridge.capture_forward(
                expert_input,
                indices,
                weights,
                routed_out,
            )
        if (
            self.training
            and not _mesh_is_recompute()
            and self._expert_shadow_backflow is not None
        ):
            self._expert_shadow_backflow.capture_forward(
                expert_input,
                indices,
                weights,
                routed_out,
            )
        if self.training and not _mesh_is_recompute() and self._cal_capture_enabled:
            self.append_calibration_sample(
                expert_input,
                indices,
                weights,
                _logits.gather(1, indices),
                routed_out,
                router_input=router_input,
                full_logits=_logits,
            )

        routed_out = self._merge_expert_family_cores(
            routed_out,
            expert_input,
            indices,
            weights,
        )

        if _prof:
            _evt_dispatch_end.record()

        if _prof:
            _evt_shared_start = torch.cuda.Event(enable_timing=True)
            _evt_shared_end = torch.cuda.Event(enable_timing=True)

        if self.n_shared_experts > 0 and self.shared_expert_use_routed_latent:
            if _prof:
                _evt_shared_start.record()
            x_shared = self._shared_expert_input(x_flat, x_latent)
            shared_out_raw = self._forward_shared_experts(x_shared)
            routed_out = self._merge_routed_latent_shared(routed_out, shared_out_raw)
            if _prof:
                _evt_shared_end.record()

        # Project back to d_model if using latent space.
        if self.latent_dim is not None:
            routed_out = self._apply_latent_shared_mixer(routed_out, batch, seq_len)
            routed_out = self.latent_up(routed_out)

        # Shared experts with a private coordinate or d_model output retain the
        # established post-latent-up merge.
        if self.n_shared_experts > 0 and not self.shared_expert_use_routed_latent:
            if _prof:
                _evt_shared_start.record()
            x_shared = self._shared_expert_input(x_flat, x_latent)
            shared_out_raw = self._forward_shared_experts(x_shared)

            if self.shared_latent_dim is not None:
                shared_out = self.shared_latent_up(shared_out_raw)
            else:
                shared_out = shared_out_raw

            # Same unconditional scale as the expert-parallel merge (identity at 1.0).
            output = routed_out + shared_out * self.shared_expert_output_scale
            if _prof:
                _evt_shared_end.record()
        else:
            output = routed_out

        if _prof:
            if self.n_shared_experts == 0:
                _evt_shared_start.record()
                _evt_shared_end.record()
            # Store events for deferred readout — avoid synchronize() inside forward.
            # Caller can synchronize once per step and read elapsed_time.
            self._profile_events = {
                "router": (_evt_router_start, _evt_router_end),
                "dispatch": (_evt_dispatch_start, _evt_dispatch_end),
                "shared": (_evt_shared_start, _evt_shared_end),
            }
            # Token count histogram (cheap, no sync needed)
            flat_eids = indices.reshape(-1)
            self._profile_token_counts = torch.bincount(
                flat_eids.int(),
                minlength=self.n_routed_experts,
            )

        return residual + output.reshape(batch, seq_len, d)

    def forward_expert(self, expert_idx: int, cached_activations: torch.Tensor) -> torch.Tensor:
        """Run a single expert on cached activations (for expert breeders).

        Breeder API: d_model in -> d_model out. Latent projections are applied
        here so breeders don't need to know about the latent space.

        Args:
            expert_idx: Index of the routed expert.
            cached_activations: (n_tokens, d_model) — post-norm activations.

        Returns:
            (n_tokens, d_model) — expert output (no routing weights applied).
        """
        if self.latent_dim is not None:
            x_latent = self.latent_down(cached_activations)
            out_latent = self._run_expert(expert_idx, x_latent)
            return self.latent_up(out_latent)
        else:
            return self._run_expert(expert_idx, cached_activations)

    def get_telemetry(self) -> dict[str, float] | None:
        """Collect routing and layer telemetry for logging.

        Calls router.update_telemetry() to refresh entropy and EMA from the
        latest expert_load_counts. Safe to call once per step after the forward
        pass — avoids the grad-checkpointing double-update problem by keeping
        telemetry updates out of the forward path.

        Returns None if no forward pass has been tracked yet.
        Otherwise returns dict with:
            routing_entropy: Entropy of routing distribution (higher = more uniform).
            activation_freq_min/max/std: Summary stats of per-expert activation frequency.
            n_dead_experts: Experts with <1% of fair-share activation (EMA).
        """
        r = self.router
        # Only update if load counts have been populated (at least one forward).
        if r.expert_load_counts.sum() == 0 and not r._ema_initialized:
            return None

        r.update_telemetry()

        freq = r.activation_freq_ema
        fair_share = r.top_k / r.n_experts
        # Normalize entropy to [0, 1] so it's comparable across different n_experts.
        import math

        max_entropy = math.log(r.n_experts) if r.n_experts > 1 else 1.0

        result = {
            "routing_entropy": r.routing_entropy.item() / max_entropy,
            "activation_freq_min": freq.min().item(),
            "activation_freq_max": freq.max().item(),
            "activation_freq_std": freq.std().item() if freq.numel() > 1 else 0.0,
            "n_dead_experts": int((freq < 0.01 * fair_share).sum().item()),
        }

        # Per-expert activation frequency distribution for architecture ablations.
        # Enables detecting emergent shared-like experts (bimodal: a few high-freq
        # experts acting as de facto shared, rest specializing).
        result["activation_freq_per_expert"] = freq.tolist()

        for name in (
            "logit_abs_mean",
            "logit_abs_max",
            "sigmoid_saturation",
            "selected_weight_entropy",
            "topk_margin",
            "semantic_oracle_overlap",
            "semantic_affinity_regret",
            "semantic_lane_mass_max_error",
            "semantic_lane_count_max_error",
            "semantic_aligned_row_load_cv",
            "semantic_free_row_load_cv_mean",
            "semantic_free_row_load_cv_max",
            "min_owned_forced_fraction",
            "min_owned_oracle_overlap",
            "min_owned_affinity_regret",
            "min_owned_selection_score_regret",
        ):
            value = getattr(r, f"_last_{name}", None)
            if value is not None:
                result[name] = float(value.detach().float().cpu())
        # Hash selection: static build-time facts, re-reported every step so
        # the route metrics carry them (docs/ops/HASH_ROUTER.md alarms).
        for name in (
            "hash_expected_load_cv",
            "hash_saturation_max_token_share",
            "hash_saturation_ratio",
        ):
            value = getattr(r, name, None)
            if value is not None:
                result[name] = float(value)

        for name, value in self._last_evolved_surrogate_stats.items():
            result[f"surrogate_{name}"] = float(value.detach().float().cpu())
        for name, value in self._last_surrogate_publication_wave_stats.items():
            result[f"surrogate_publication_{name}"] = float(value)
        if self._last_surrogate_health_stats:
            component_names = sorted(
                {
                    name
                    for expert_stats in self._last_surrogate_health_stats.values()
                    for name in expert_stats
                }
            )
            for name in component_names:
                values = [
                    expert_stats[name]
                    for expert_stats in self._last_surrogate_health_stats.values()
                    if name in expert_stats
                ]
                if values:
                    result[f"surrogate_health_{name}_min"] = min(values)
                    result[f"surrogate_health_{name}_mean"] = sum(values) / len(values)
                    result[f"surrogate_health_{name}_max"] = max(values)
        if hasattr(self, "_surr_version_buf"):
            versions = self._surr_version_buf.detach()
            ages = self._surr_age_buf.detach()
            result["surrogate_version_min"] = int(versions.min().cpu())
            result["surrogate_version_max"] = int(versions.max().cpu())
            result["surrogate_age_max"] = int(ages.max().cpu())
            decisions = self._last_surrogate_publication_stats.values()
            decisions = list(decisions)
            if decisions:
                result["surrogate_publication_accept_rate"] = sum(
                    bool(getattr(decision, "accepted", False)) for decision in decisions
                ) / len(decisions)
                result["surrogate_publication_lcb_mean"] = sum(
                    float(getattr(decision, "lower_confidence_bound", 0.0))
                    for decision in decisions
                ) / len(decisions)

        return result

    def extract_expert(self, idx: int) -> dict[str, torch.Tensor]:
        """Extract expert weights as a state dict.

        Args:
            idx: Expert index.

        Returns:
            State dict for the expert.
        """
        return deepcopy(self.experts[idx].state_dict())

    def _dg_record_start(self, name: str) -> torch.cuda.Event | None:
        """Record a CUDA start event for DeepGEMM timing (no-op if profiling disabled)."""
        if not self._profile_experts:
            return None
        evt = torch.cuda.Event(enable_timing=True)
        evt.record()
        return evt

    def _dg_record_end(self, name: str, start_evt: torch.cuda.Event | None):
        """Record a CUDA end event and store the (name, start, end) tuple."""
        if start_evt is None:
            return
        end_evt = torch.cuda.Event(enable_timing=True)
        end_evt.record()
        self._dg_timing_events.append((name, start_evt, end_evt))

    def collect_deepgemm_timings(self) -> dict[str, float]:
        """Synchronize and collect accumulated DeepGEMM timings.

        Returns dict of {component: total_ms}. Resets accumulators.
        Call once per step after backward completes.
        """
        if not self._dg_timing_events:
            return {}
        torch.cuda.synchronize()
        result: dict[str, float] = {}
        for name, start, end in self._dg_timing_events:
            ms = start.elapsed_time(end)
            result[name] = result.get(name, 0.0) + ms
        self._dg_timing_events.clear()
        return result

    def inject_expert(self, idx: int, state_dict: dict[str, torch.Tensor]) -> None:
        """Replace an expert's weights.

        Args:
            idx: Expert index.
            state_dict: New weights to load.
        """
        self.experts[idx].load_state_dict(state_dict)
        # Invalidate weight caches so they rebuild with new weights
        if hasattr(self, "_deepgemm_cache"):
            self._deepgemm_cache.invalidate()
        self.invalidate_ternary_cache(idx)
        self.invalidate_owned_cache()
