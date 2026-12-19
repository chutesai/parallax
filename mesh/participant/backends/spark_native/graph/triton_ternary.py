"""Fused ternary matmul via Triton — operates directly on 2-bit packed weights.

Avoids materializing the full bf16 weight matrix. For a (M, K) bf16 input x and
(N, K/4) uint8 packed ternary weight W with scalar alpha, computes:

    y = x @ (W_unpacked * alpha)^T

where W_unpacked has values in {-1, 0, 1}.

Packing format (same as packed_ternary.py):
    4 values per uint8 byte, 2 bits each, LSB first.
    Encoding: 00=0, 01=+1, 10=-1.

The kernel tiles over M and N, loops over K in chunks. Each iteration loads
one packed byte (4 ternary values) and the corresponding 4 input values,
then does ternary multiply-accumulate without ever creating a dense weight
matrix.

Autograd Function wrapper: gradients flow through x (for backbone training)
but not through packed_w (experts are frozen in production).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _ternary_matmul_kernel(
    # Pointers
    x_ptr,  # (M, K) bf16
    packed_w_ptr,  # (N, K_packed) uint8, K_packed = ceil(K/4)
    out_ptr,  # (M, N) bf16
    alpha_ptr,  # scalar f32
    # Dimensions
    M,  # number of tokens
    N,  # out_features
    # Strides (in elements, not bytes)
    stride_xm,  # x stride along M
    stride_xk,  # x stride along K
    stride_wn,  # packed_w stride along N
    stride_wk,  # packed_w stride along K_packed
    stride_om,  # out stride along M
    stride_on,  # out stride along N
    # Constexpr tile sizes and dimensions
    K: tl.constexpr,  # in_features (original, before padding)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 4
):
    """Fused ternary matmul kernel.

    Each program instance computes a (BLOCK_M, BLOCK_N) tile of the output.
    Inner loop iterates over K in steps of BLOCK_K (which must be a multiple
    of 4 since we unpack 4 values per byte).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Row/col offsets for this tile
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # (BLOCK_M,)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # (BLOCK_N,)

    # Accumulator in fp32 for precision
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Loop over K dimension in steps of BLOCK_K (always multiple of 4)
    # BLOCK_K elements = BLOCK_K/4 packed bytes
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // 4
    K_PACKED: tl.constexpr = (K + 3) // 4

    for k_start in range(0, K_PACKED, BLOCK_K_PACKED):
        # --- Load packed weights: (BLOCK_N, BLOCK_K_PACKED) uint8 ---
        offs_kp = k_start + tl.arange(0, BLOCK_K_PACKED)  # packed col indices
        w_ptrs = packed_w_ptr + offs_n[:, None] * stride_wn + offs_kp[None, :] * stride_wk
        w_mask = (offs_n[:, None] < N) & (offs_kp[None, :] < K_PACKED)
        packed = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.uint8)  # (BLOCK_N, BLOCK_K_PACKED)

        # --- Unpack 4 ternary values per byte ---
        # Each packed byte: bits [1:0]=v0, [3:2]=v1, [5:4]=v2, [7:6]=v3
        # After unpack: 0=zero, 1=+1, 2=-1
        v0 = (packed & 0x03).to(tl.int8)  # (BLOCK_N, BLOCK_K_PACKED)
        v1 = ((packed >> 2) & 0x03).to(tl.int8)
        v2 = ((packed >> 4) & 0x03).to(tl.int8)
        v3 = ((packed >> 6) & 0x03).to(tl.int8)

        # For each of the 4 sub-columns, load x and do ternary MAC
        for sub in range(4):
            # Which ternary values to use
            w_tern = tl.where(
                sub == 0, v0, tl.where(sub == 1, v1, tl.where(sub == 2, v2, v3))
            )  # (BLOCK_N, BLOCK_K_PACKED)

            # Corresponding K indices
            offs_k_full = (k_start + tl.arange(0, BLOCK_K_PACKED)) * 4 + sub

            # Load x block: (BLOCK_M, BLOCK_K_PACKED)
            x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k_full[None, :] * stride_xk
            x_mask = (offs_m[:, None] < M) & (offs_k_full[None, :] < K)
            x_val = tl.load(x_ptrs, mask=x_mask, other=0.0).to(
                tl.float32
            )  # (BLOCK_M, BLOCK_K_PACKED)

            # Ternary logic: w=1 -> +x, w=2 -> -x, w=0 -> 0
            # Compute contribution: (BLOCK_N, BLOCK_K_PACKED) -> need to contract over K_PACKED
            w_float = tl.where(w_tern == 1, 1.0, tl.where(w_tern == 2, -1.0, 0.0)).to(
                tl.float32
            )  # (BLOCK_N, BLOCK_K_PACKED)

            # acc += x_val @ w_float^T  ->  (BLOCK_M, BLOCK_K_PACKED) @ (BLOCK_K_PACKED, BLOCK_N)
            acc += tl.dot(x_val.to(tl.bfloat16), tl.trans(w_float).to(tl.bfloat16))

    # Multiply by alpha
    alpha = tl.load(alpha_ptr).to(tl.float32)
    acc = acc * alpha

    # Store output
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)


def ternary_matmul(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    alpha: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Compute y = x @ (W * alpha)^T where W is 2-bit packed ternary.

    Args:
        x: (M, K) bf16 input tensor.
        packed_w: (N, K_packed) uint8 packed ternary weights. K_packed = ceil(K/4).
        alpha: scalar f32 scale factor.
        out_features: N (number of output features / rows in W).
        in_features: K (original input dimension before packing).

    Returns:
        (M, N) bf16 output tensor.
    """
    assert x.dtype == torch.bfloat16, f"x must be bf16, got {x.dtype}"
    assert packed_w.dtype == torch.uint8, f"packed_w must be uint8, got {packed_w.dtype}"
    assert x.is_cuda and packed_w.is_cuda, "inputs must be on CUDA"

    M, K = x.shape
    N = out_features
    K_packed = math.ceil(in_features / 4)

    assert K == in_features, f"x.shape[1]={K} != in_features={in_features}"
    assert packed_w.shape == (N, K_packed), (
        f"packed_w shape {packed_w.shape} != expected ({N}, {K_packed})"
    )

    # Ensure alpha is f32 scalar on same device
    alpha = alpha.to(dtype=torch.float32, device=x.device).contiguous()
    if alpha.dim() > 0:
        alpha = alpha.view(1)[0:1].contiguous()  # ensure 1-element contiguous
    else:
        alpha = alpha.unsqueeze(0).contiguous()

    # Ensure x is contiguous
    x = x.contiguous()
    packed_w = packed_w.contiguous()

    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

    # Tile sizes — tuned for typical expert shapes
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 64  # must be multiple of 4

    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N),
    )

    _ternary_matmul_kernel[grid](
        x,
        packed_w,
        out,
        alpha,
        M,
        N,
        x.stride(0),
        x.stride(1),
        packed_w.stride(0),
        packed_w.stride(1),
        out.stride(0),
        out.stride(1),
        K=in_features,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    return out


class TernaryMatmulFunction(torch.autograd.Function):
    """Autograd wrapper for fused ternary matmul.

    Forward: y = ternary_matmul(x, packed_w, alpha)
    Backward: grad flows through x only (packed_w is frozen).

    grad_x = grad_output @ W_unpacked * alpha
    This requires unpacking W for the backward pass, but that is acceptable
    since backward is only needed during composer training (not on workers).
    """

    @staticmethod
    def forward(ctx, x, packed_w, alpha, out_features, in_features):
        y = ternary_matmul(x, packed_w, alpha, out_features, in_features)
        ctx.save_for_backward(packed_w, alpha)
        ctx.out_features = out_features
        ctx.in_features = in_features
        return y

    @staticmethod
    def backward(ctx, grad_output):
        packed_w, alpha = ctx.saved_tensors
        out_features = ctx.out_features
        in_features = ctx.in_features

        # grad_x = grad_output @ (W * alpha)
        # We use the Triton kernel for this too: grad_output is (M, N), we need
        # (M, K) = grad_output @ W_scaled. This is grad_output @ (W * alpha)
        # which is matmul with W (not W^T), so we need W^T packed.
        # Simpler: just unpack W for backward. Backward is rare (composer only).
        from mesh.participant.backends.spark_native.graph.packed_ternary import unpack_ternary

        w_int8 = unpack_ternary(packed_w, out_features, in_features)
        w_float = w_int8.to(grad_output.dtype).to(grad_output.device) * alpha.to(
            grad_output.dtype
        ).to(grad_output.device)
        grad_x = grad_output @ w_float  # (M, N) @ (N, K) -> (M, K)

        # No gradient for packed_w, alpha, out_features, in_features
        return grad_x, None, None, None, None


def ternary_matmul_autograd(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    alpha: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Differentiable fused ternary matmul (gradient flows through x only).

    Drop-in replacement for:
        w = unpack_ternary(packed_w, N, K).to(x.dtype) * alpha
        y = F.linear(x, w)

    But the forward pass never materializes the full bf16 weight matrix.

    Args:
        x: (M, K) bf16 input, may require grad.
        packed_w: (N, K/4) uint8 packed ternary weights (frozen, no grad).
        alpha: scalar f32 scale.
        out_features: N.
        in_features: K.

    Returns:
        (M, N) bf16 output.
    """
    return TernaryMatmulFunction.apply(x, packed_w, alpha, out_features, in_features)
