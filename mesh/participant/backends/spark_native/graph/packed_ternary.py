"""2-bit packed ternary storage for frozen expert weights.

Stores {-1, 0, 1} weights as 2-bit values packed 4 per byte:
  00 = 0, 01 = +1, 10 = -1 (unsigned 2-bit encoding)

Plus one fp32 alpha scale per matrix. Memory: 0.25 bytes/param + 4 bytes
scale ~ 8x smaller than bf16.

Used for ALL experts in multi-composer mode (owned + non-owned). Owned
experts use PackedTernaryParamProxy for worker update application
(unpack → add delta → requantize → repack). Non-owned experts are dropped
after surrogates are fitted.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pack_ternary(w_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed ternary {-1, 0, 1} int8 tensor into uint8 (4 values per byte).

    Encoding: -1 -> 2, 0 -> 0, +1 -> 1 (unsigned 2-bit).

    Args:
        w_int8: (out_features, in_features) int8 tensor with values in {-1, 0, 1}.

    Returns:
        (out_features, ceil(in_features/4)) uint8 tensor.
    """
    out_features, in_features = w_int8.shape
    # Map signed to unsigned: {-1, 0, 1} -> {2, 0, 1}
    unsigned = (w_int8.to(torch.int16) % 3).to(torch.uint8)  # -1 % 3 = 2

    # Pad in_features to multiple of 4
    pad_to = math.ceil(in_features / 4) * 4
    if pad_to > in_features:
        unsigned = F.pad(unsigned, (0, pad_to - in_features), value=0)

    # Reshape to groups of 4 and pack
    unsigned = unsigned.reshape(out_features, -1, 4)
    packed = (
        unsigned[:, :, 0]
        | (unsigned[:, :, 1] << 2)
        | (unsigned[:, :, 2] << 4)
        | (unsigned[:, :, 3] << 6)
    )
    return packed.contiguous()


def unpack_ternary(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Unpack uint8 packed ternary back to signed {-1, 0, 1} tensor.

    Args:
        packed: (out_features, ceil(in_features/4)) uint8 tensor.
        out_features: Original output dimension.
        in_features: Original input dimension.

    Returns:
        (out_features, in_features) int8 tensor with values in {-1, 0, 1}.
    """
    # Extract 4 values per byte
    v0 = packed & 0x03
    v1 = (packed >> 2) & 0x03
    v2 = (packed >> 4) & 0x03
    v3 = (packed >> 6) & 0x03

    # Interleave back: (out, packed_cols, 4)
    unpacked = torch.stack([v0, v1, v2, v3], dim=-1)
    unpacked = unpacked.reshape(out_features, -1)[:, :in_features]

    # Map unsigned back to signed: {0, 1, 2} -> {0, 1, -1}
    signed = unpacked.to(torch.int8)
    signed[signed == 2] = -1
    return signed


class PackedTernaryLinear(nn.Module):
    """Frozen ternary linear layer in 2-bit packed format.

    Stores {-1, 0, 1} weights packed 4 per byte with one fp32 alpha scale.
    Forward dequantizes on-the-fly. Not trainable — inference/calibration only.

    Memory: ~0.25 bytes/param vs 2 bytes/param for bf16 (8x savings).
    """

    def __init__(
        self,
        packed_w: torch.Tensor,
        alpha: torch.Tensor,
        out_features: int,
        in_features: int,
    ):
        super().__init__()
        self.register_buffer("packed_w", packed_w)
        self.register_buffer("alpha", alpha)
        self.out_features = out_features
        self.in_features = in_features
        # CPU-pinned bf16 residual: what requantization discards.
        # Plain attribute (not register_buffer) so it stays CPU, excluded
        # from .to(device) and state_dict().
        self._residual: torch.Tensor | None = None

    @staticmethod
    def from_ternary_linear(tl) -> PackedTernaryLinear:
        """Convert a TernaryLinear (or any module with .weight) to packed format.

        Args:
            tl: Module with .weight attribute containing ternary-quantizable weights.

        Returns:
            PackedTernaryLinear with 2-bit packed weights.
        """
        w = tl.weight.data
        out_features, in_features = w.shape
        alpha = w.abs().mean().clamp(min=1e-5)
        w_quant = (w / alpha).round().clamp(-1, 1).to(torch.int8)
        packed = pack_ternary(w_quant)
        ptl = PackedTernaryLinear(
            packed_w=packed.cpu(),
            alpha=alpha.cpu().float(),
            out_features=out_features,
            in_features=in_features,
        )
        # Capture initial quantization residual in CPU pinned memory
        dequant = w_quant.to(w.dtype) * alpha.to(w.dtype)
        res = (w.to(torch.bfloat16) - dequant.to(torch.bfloat16)).cpu()
        ptl._residual = res.pin_memory() if torch.cuda.is_available() else res
        return ptl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            from mesh.participant.backends.spark_native.graph.triton_ternary import ternary_matmul_autograd

            return ternary_matmul_autograd(
                x,
                self.packed_w.to(x.device),
                self.alpha,
                self.out_features,
                self.in_features,
            )
        # CPU / non-bf16 fallback
        w = unpack_ternary(
            self.packed_w.to(x.device),
            self.out_features,
            self.in_features,
        )
        w = w.to(x.dtype) * self.alpha.to(x.dtype).to(x.device)
        return F.linear(x, w)

    def dequantize(self) -> torch.Tensor:
        """Unpack to {-alpha, 0, +alpha} bf16 tensor, shape (out, in)."""
        w_int8 = unpack_ternary(self.packed_w, self.out_features, self.in_features)
        return w_int8.to(torch.bfloat16) * self.alpha.to(device=w_int8.device, dtype=torch.bfloat16)

    def invalidate_cache(self):
        """No-op (placeholder for future weight caching)."""
        pass

    def extra_repr(self) -> str:
        return (
            f"out={self.out_features}, in={self.in_features}, packed_bytes={self.packed_w.numel()}"
        )


class PackedTernaryExpertMLP(nn.Module):
    """Frozen ternary expert MLP in 2-bit packed format.

    Drop-in replacement for TernaryExpertMLP during calibration.
    Forward dequantizes both projections on-the-fly.
    """

    def __init__(self, up_proj: PackedTernaryLinear, down_proj: PackedTernaryLinear):
        super().__init__()
        self.up_proj = up_proj
        self.down_proj = down_proj

    @staticmethod
    def from_ternary_expert(expert) -> PackedTernaryExpertMLP:
        """Convert a TernaryExpertMLP to packed format."""
        return PackedTernaryExpertMLP(
            up_proj=PackedTernaryLinear.from_ternary_linear(expert.up_proj),
            down_proj=PackedTernaryLinear.from_ternary_linear(expert.down_proj),
        )

    def dequantize_up(self) -> torch.Tensor:
        """Unpack up_proj to bf16 tensor, shape (hidden, d)."""
        return self.up_proj.dequantize()

    def dequantize_down(self) -> torch.Tensor:
        """Unpack down_proj to bf16 tensor, shape (d, hidden)."""
        return self.down_proj.dequantize()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        h = torch.relu(h) ** 2
        return self.down_proj(h)


class PackedTernaryParamProxy:
    """Proxy that makes PackedTernaryExpertMLP look like a standard param to UpdateApplier.

    Same interface as FP8ParamProxy: UpdateApplier does param.data.view(-1).add_(delta),
    this proxy unpacks to bf16 on read, requantizes+repacks on flush().
    """

    def __init__(self, expert: PackedTernaryExpertMLP, param_name: str) -> None:
        self._expert = expert
        self._param_name = param_name
        proj = getattr(expert, param_name)
        self._shape = (proj.out_features, proj.in_features)

    @property
    def shape(self):
        return torch.Size(self._shape)

    @property
    def device(self):
        return getattr(self._expert, self._param_name).packed_w.device

    def numel(self):
        return self._shape[0] * self._shape[1]

    @property
    def data(self) -> "_PackedTernaryDataView":
        return _PackedTernaryDataView(self._expert, self._param_name, self._shape)

    @property
    def dtype(self):
        return torch.bfloat16


class _PackedTernaryDataView:
    """View-like object for PackedTernaryParamProxy.data.

    Lazily unpacks to bf16 on first access, tracks mutations, requantizes
    to ternary and repacks when flush() is called.
    """

    def __init__(self, expert: PackedTernaryExpertMLP, param_name: str, shape: tuple) -> None:
        self._expert = expert
        self._param_name = param_name
        self._shape = shape
        self._bf16: torch.Tensor | None = None
        self._dirty = False

    def _ensure_bf16(self) -> torch.Tensor:
        if self._bf16 is None:
            proj = getattr(self._expert, self._param_name)
            w_int8 = unpack_ternary(proj.packed_w, proj.out_features, proj.in_features)
            self._bf16 = w_int8.to(torch.bfloat16) * proj.alpha.to(torch.bfloat16)
            # Add residual to reconstruct full bf16 shadow weight
            if proj._residual is not None:
                self._bf16.add_(proj._residual.to(self._bf16.device))
        return self._bf16

    def view(self, *shape) -> torch.Tensor:
        self._dirty = True
        return self._ensure_bf16().view(*shape)

    def numel(self) -> int:
        return self._shape[0] * self._shape[1]

    @property
    def shape(self):
        return torch.Size(self._shape)

    @property
    def device(self):
        return getattr(self._expert, self._param_name).packed_w.device

    @property
    def dtype(self):
        return torch.bfloat16

    def clone(self) -> torch.Tensor:
        return self._ensure_bf16().clone()

    def flush(self):
        """Requantize mutated bf16 back to packed ternary, capturing residual."""
        if not self._dirty or self._bf16 is None:
            return
        proj = getattr(self._expert, self._param_name)
        x = self._bf16  # full shadow: dequant + old_residual + applied deltas

        # Alpha in fp32 over ALL elements — matches TernaryExpertMLP._ternary_quantize
        # fp32 reduction avoids bf16 precision loss on 2.3M element mean
        alpha = x.float().abs().mean().clamp(min=1e-5)

        # Quantize
        q = (x / alpha).round().clamp(-1, 1)

        # Residual = what requantization discards (stays on GPU, copied into pinned CPU)
        gpu_residual = (x - q * alpha).to(torch.bfloat16)
        if proj._residual is None:
            _pin = torch.cuda.is_available()
            proj._residual = torch.empty_like(gpu_residual, device="cpu", pin_memory=_pin)
        proj._residual.copy_(gpu_residual)  # GPU→pinned CPU, reuses allocation

        # Store packed ternary + alpha on GPU
        packed = pack_ternary(q.to(torch.int8))
        proj.packed_w.copy_(packed.to(proj.packed_w.device))
        proj.alpha.copy_(alpha.float().to(proj.alpha.device))
        proj.invalidate_cache()
        self._dirty = False
