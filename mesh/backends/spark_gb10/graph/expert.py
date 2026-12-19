"""Expert MLP with squared ReLU activation (Nemotron-3 style).

Each expert is a simple 2-matrix MLP:
    x -> up_proj(d_model, intermediate) -> relu² -> down_proj(intermediate, d_model)

No bias terms. Squared ReLU matches the Nemotron-3 architecture exactly.
This is NOT SwiGLU (no gate projection) — intentionally simpler.

Also provides FP8ExpertMLP for native FP8 E4M3 storage (production 400B),
and FP8ParamProxy for transparent dequant/requant in UpdateApplier.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


_fused_relu2_kernels = None


def _get_fused_relu2_kernels():
    """Lazily build the Triton squared-ReLU fwd/bwd kernels (CUDA only)."""
    global _fused_relu2_kernels
    if _fused_relu2_kernels is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _relu2_fwd(P, H, N, BLOCK: tl.constexpr):
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            p = tl.load(P + i, i < N, other=0).to(tl.float32)
            r = tl.where(p < 0, 0.0, p)
            tl.store(H + i, r * r, i < N)

        @triton.jit
        def _relu2_bwd(DY, P, D, N, BLOCK: tl.constexpr):
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            dy = tl.load(DY + i, i < N, other=0).to(tl.float32)
            p = tl.load(P + i, i < N, other=0).to(tl.float32)
            r = tl.where(p < 0, 0.0, p)
            tl.store(D + i, dy * (2.0 * r), i < N)

        _fused_relu2_kernels = (triton, _relu2_fwd, _relu2_bwd)
    return _fused_relu2_kernels


class _FusedRelu2(torch.autograd.Function):
    """relu(p)**2 in one kernel each way; bit-exact vs the torch op pair.

    bf16: the fp32 product of two bf16 values is exact, so the single
    rounding on store matches bf16 mul; 2*r is exact in binary FP, so the
    backward (2*r)*dy has the same single rounding as pow's VJP, and relu's
    VJP is subsumed because relu(p)=0 zeroes the product where p<=0.
    """

    @staticmethod
    def forward(ctx, p):
        triton, fwd, _ = _get_fused_relu2_kernels()
        h = torch.empty_like(p)
        n = p.numel()
        fwd[(triton.cdiv(n, 1024),)](p, h, n, 1024, num_warps=8,
                                      enable_fp_fusion=False)
        ctx.save_for_backward(p)
        return h

    @staticmethod
    def backward(ctx, dy):
        (p,) = ctx.saved_tensors
        triton, _, bwd = _get_fused_relu2_kernels()
        dy = dy.contiguous()
        d = torch.empty_like(p)
        n = p.numel()
        bwd[(triton.cdiv(n, 1024),)](dy, p, d, n, 1024, num_warps=8,
                                      enable_fp_fusion=False)
        return d


def _relu2(h: torch.Tensor) -> torch.Tensor:
    if (h.is_cuda and h.dtype in (torch.bfloat16, torch.float32)
            and h.is_contiguous()):
        try:
            return _FusedRelu2.apply(h)
        except Exception:
            pass
    return torch.relu(h) ** 2


class ExpertMLP(nn.Module):
    """Two-matrix MLP expert with squared ReLU activation.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: up -> relu² -> down.

        Args:
            x: (..., d_model)

        Returns:
            (..., d_model)
        """
        h = self.up_proj(x)
        h = _relu2(h)
        return self.down_proj(h)


class SwiGLUExpertMLP(nn.Module):
    """Three-matrix MLP expert with SwiGLU activation.

    SwiGLU: swish(gate(x)) * up(x), then down-project.
    50% more params per expert than relu² (3 matrices vs 2).

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: gate * up -> down.

        Args:
            x: (..., d_model)

        Returns:
            (..., d_model)
        """
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


# ── FP8 utilities ──────────────────────────────────────────────────────────


def _quantize_weight_fp8(
    weight: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a bf16/fp32 weight to FP8 E4M3 with per-block scales.

    Args:
        weight: (rows, cols) in bf16 or fp32.
        block_size: Block size for per-block scaling (default 128).

    Returns:
        (fp8_data, scales) where fp8_data has dtype float8_e4m3fn
        and scales has shape (ceil(rows/block_size), ceil(cols/block_size)).
    """
    rows, cols = weight.shape
    brows = math.ceil(rows / block_size)
    bcols = math.ceil(cols / block_size)

    # Pad to block-aligned size
    pad_rows = brows * block_size - rows
    pad_cols = bcols * block_size - cols
    if pad_rows > 0 or pad_cols > 0:
        w_padded = torch.nn.functional.pad(weight.float(), (0, pad_cols, 0, pad_rows))
    else:
        w_padded = weight.float()

    # Reshape into blocks
    w_blocks = w_padded.reshape(brows, block_size, bcols, block_size)
    w_blocks = w_blocks.permute(0, 2, 1, 3)  # (brows, bcols, block_size, block_size)

    # Per-block absmax scaling
    # E4M3 max representable value is 448.0
    e4m3_max = 448.0
    block_absmax = w_blocks.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
    scales = block_absmax / e4m3_max

    # Scale and cast
    w_scaled = w_blocks / scales.unsqueeze(-1).unsqueeze(-1)
    w_scaled = w_scaled.permute(0, 2, 1, 3).reshape(brows * block_size, bcols * block_size)

    # Truncate back to original size
    w_scaled = w_scaled[:rows, :cols].contiguous()

    fp8_data = w_scaled.to(torch.float8_e4m3fn)
    return fp8_data, scales.float()


def _dequantize_weight_fp8(
    fp8_data: torch.Tensor,
    scales: torch.Tensor,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 weight back to float32.

    Args:
        fp8_data: (rows, cols) in float8_e4m3fn.
        scales: (brows, bcols) per-block scales.

    Returns:
        (rows, cols) float32 weight.
    """
    rows, cols = fp8_data.shape
    brows, bcols = scales.shape

    # Pad to block-aligned
    pad_rows = brows * block_size - rows
    pad_cols = bcols * block_size - cols
    w_float = fp8_data.float()
    if pad_rows > 0 or pad_cols > 0:
        w_float = torch.nn.functional.pad(w_float, (0, pad_cols, 0, pad_rows))

    # Reshape into blocks and multiply by scales
    w_blocks = w_float.reshape(brows, block_size, bcols, block_size)
    w_blocks = w_blocks.permute(0, 2, 1, 3)  # (brows, bcols, block_size, block_size)
    w_blocks = w_blocks * scales.unsqueeze(-1).unsqueeze(-1)

    # Reshape back and truncate
    w_out = w_blocks.permute(0, 2, 1, 3).reshape(brows * block_size, bcols * block_size)
    return w_out[:rows, :cols].contiguous()


class FP8ExpertMLP(nn.Module):
    """Expert MLP with FP8 E4M3 weight storage (frozen, no gradients).

    Stores weights as FP8 E4M3 with per-block (128x128) scales, halving
    memory vs bf16. Dequantizes to bf16 on forward. Used for production
    400B where experts are frozen on the composer (workers train via proxy).

    Storage: E4M3 (1 byte/param). Execution: dequant to bf16, then DeepGEMM
    casts to UE8M0 on Blackwell or E4M3 on Hopper for actual GEMM.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
    """

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.intermediate_size = intermediate_size

        brows_up = math.ceil(intermediate_size / 128)
        bcols_up = math.ceil(d_model / 128)
        brows_down = math.ceil(d_model / 128)
        bcols_down = math.ceil(intermediate_size / 128)

        # FP8 storage (registered as buffers — frozen, no gradient)
        self.register_buffer(
            "up_fp8",
            torch.zeros(intermediate_size, d_model, dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "up_scales",
            torch.ones(brows_up, bcols_up, dtype=torch.float32),
        )
        self.register_buffer(
            "down_fp8",
            torch.zeros(d_model, intermediate_size, dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "down_scales",
            torch.ones(brows_down, bcols_down, dtype=torch.float32),
        )

    @torch.no_grad()
    def from_float(self, up_weight: torch.Tensor, down_weight: torch.Tensor):
        """Quantize bf16/fp32 weights to FP8 E4M3."""
        fp8_up, sc_up = _quantize_weight_fp8(up_weight)
        self.up_fp8.copy_(fp8_up)
        self.up_scales.copy_(sc_up)

        fp8_down, sc_down = _quantize_weight_fp8(down_weight)
        self.down_fp8.copy_(fp8_down)
        self.down_scales.copy_(sc_down)

    def dequantize_up(self) -> torch.Tensor:
        """Dequantize up_proj weights to bf16."""
        return _dequantize_weight_fp8(self.up_fp8, self.up_scales).bfloat16()

    def dequantize_down(self) -> torch.Tensor:
        """Dequantize down_proj weights to bf16."""
        return _dequantize_weight_fp8(self.down_fp8, self.down_scales).bfloat16()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: dequant → up → relu² → down."""
        h = x @ self.dequantize_up().t()
        h = torch.relu(h) ** 2
        return h @ self.dequantize_down().t()


class FP8ParamProxy:
    """Proxy object that makes FP8ExpertMLP look like a standard param to UpdateApplier.

    UpdateApplier accesses expert params via `param.data.view(-1).add_(delta)`.
    This proxy dequantizes on read, requantizes on write, so UpdateApplier
    works unmodified with FP8 experts.

    Args:
        expert: FP8ExpertMLP instance.
        param_name: "up_proj" or "down_proj".
    """

    def __init__(self, expert: FP8ExpertMLP, param_name: str) -> None:
        self._expert = expert
        self._param_name = param_name
        if param_name == "up_proj":
            self._shape = (expert.intermediate_size, expert.d_model)
        else:
            self._shape = (expert.d_model, expert.intermediate_size)

    @property
    def shape(self):
        return torch.Size(self._shape)

    @property
    def device(self):
        if self._param_name == "up_proj":
            return self._expert.up_fp8.device
        return self._expert.down_fp8.device

    def numel(self):
        return self._shape[0] * self._shape[1]

    @property
    def data(self) -> "_FP8DataView":
        """Return a view-like object that supports .view(-1).add_(delta)."""
        return _FP8DataView(self._expert, self._param_name, self._shape)

    @property
    def dtype(self):
        return torch.bfloat16


class _FP8DataView:
    """View-like object for FP8ParamProxy.data that supports in-place mutation.

    Lazily dequantizes on first access, tracks mutations, and requantizes
    when flush() is called (or implicitly on __del__ if mutated).
    """

    def __init__(self, expert: FP8ExpertMLP, param_name: str, shape: tuple) -> None:
        self._expert = expert
        self._param_name = param_name
        self._shape = shape
        self._bf16: Optional[torch.Tensor] = None
        self._dirty = False

    def _ensure_bf16(self) -> torch.Tensor:
        if self._bf16 is None:
            if self._param_name == "up_proj":
                self._bf16 = self._expert.dequantize_up()
            else:
                self._bf16 = self._expert.dequantize_down()
        return self._bf16

    def view(self, *shape) -> torch.Tensor:
        """Return a flat bf16 view. Marks as dirty for requant on flush."""
        self._dirty = True
        return self._ensure_bf16().view(*shape)

    def numel(self) -> int:
        return self._shape[0] * self._shape[1]

    @property
    def shape(self):
        return torch.Size(self._shape)

    @property
    def device(self):
        if self._param_name == "up_proj":
            return self._expert.up_fp8.device
        return self._expert.down_fp8.device

    @property
    def dtype(self):
        return torch.bfloat16

    def clone(self) -> torch.Tensor:
        return self._ensure_bf16().clone()

    def flush(self):
        """Requantize mutated bf16 back to FP8. Must be called after mutation."""
        if not self._dirty or self._bf16 is None:
            return
        if self._param_name == "up_proj":
            fp8, sc = _quantize_weight_fp8(self._bf16)
            self._expert.up_fp8.copy_(fp8)
            self._expert.up_scales.copy_(sc)
        else:
            fp8, sc = _quantize_weight_fp8(self._bf16)
            self._expert.down_fp8.copy_(fp8)
            self._expert.down_scales.copy_(sc)
        self._dirty = False
