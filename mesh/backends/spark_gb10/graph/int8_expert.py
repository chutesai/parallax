"""Quantized Expert MLPs for MESH (int8 and int4).

Two forward modes:
  - Float forward (default): Uses .weight (float Parameter) for training/ES.
    Int8 buffers are checkpoint/shipping representation.
  - Int8 forward (use_int8_forward=True): Uses torch._int_mm for actual int8
    matmul on tensor cores. ~2x faster than fp16 on SM>=80. Dynamic per-token
    activation quantization. For ES worker evaluation where approximate fitness
    is sufficient.

Int8ExpertMLP / Int4ExpertMLP: Drop-in replacements for ExpertMLP using clipped
ReLU (relu² produces only 9 unique int8 values; clipped ReLU is quant-friendly).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Linear):
    """Linear layer with per-channel int8 quantization buffers.

    Two forward modes controlled by use_int8_forward:
      - False (default): F.linear(x, self.weight) — float matmul for training.
      - True: torch._int_mm with dynamic activation quantization — int8 tensor
        core matmul for fast approximate inference (ES workers).

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        use_int8_forward: If True, forward uses int8 matmul.
    """

    def __init__(self, in_features: int, out_features: int, use_int8_forward: bool = False) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.use_int8_forward = use_int8_forward
        # Int8 checkpoint/shipping buffers (not parameters — won't be perturbed).
        self.register_buffer(
            "weight_int8",
            torch.zeros(out_features, in_features, dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(out_features, dtype=torch.float32),
        )
        # Initialize int8 from current float weights.
        self.quantize_from_float(self.weight.data)

    def quantize_from_float(self, w: torch.Tensor) -> None:
        """Update int8 buffers from a float weight tensor.

        Per-channel (per output row) symmetric quantization to int8.
        """
        # Per-channel absmax scale.
        amax = w.abs().amax(dim=1).clamp(min=1e-12)
        scale = amax / 127.0
        w_int8 = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)
        self.weight_int8.copy_(w_int8)
        self.weight_scale.copy_(scale)

    def dequantize(self) -> torch.Tensor:
        """Reconstruct float weights from int8 buffers."""
        return self.weight_int8.float() * self.weight_scale.unsqueeze(1)

    def commit_to_int8(self) -> None:
        """Snap .weight to int8 lattice using per-channel half-bin threshold.

        Only modifies weight values where accumulated float drift exceeds
        half a quantization bin width. Reduces quantization noise.
        """
        w = self.weight.data
        dequant = self.dequantize()
        # Lattice step = scale (one int8 increment * scale = scale).
        # Half-bin = scale / 2.
        half_bin = (self.weight_scale / 2.0).unsqueeze(1)
        drift = (w - dequant).abs()
        # Mask: True where drift exceeds half-bin (per element).
        needs_update = drift > half_bin
        if needs_update.any():
            # Re-quantize from current float weights.
            self.quantize_from_float(w)
            # Snap float weight to the int8 lattice.
            self.weight.data.copy_(self.dequantize())

    def forward_int8(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using int8 matmul on tensor cores.

        Dynamic per-token activation quantization + int8 weight matmul.
        Requires CUDA SM>=80.
        """
        orig_shape = x.shape  # (..., in_features)
        x_2d = x.reshape(-1, x.shape[-1])  # (N, in_features)
        n = x_2d.shape[0]

        # Dynamic per-token activation quantization.
        x_scale = x_2d.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
        x_int8 = (x_2d / x_scale).round().clamp(-128, 127).to(torch.int8)

        # torch._int_mm requires N to be aligned (multiple of 8 on most GPUs).
        align = 8
        pad_n = (align - n % align) % align
        if pad_n > 0:
            x_int8 = F.pad(x_int8, (0, 0, 0, pad_n))

        # Int8 matmul: (N_padded, in) @ (in, out) -> (N_padded, out) in int32.
        wt = self.weight_int8.t().contiguous()
        out_int32 = torch._int_mm(x_int8, wt)

        # Remove padding.
        if pad_n > 0:
            out_int32 = out_int32[:n]

        # Rescale: multiply by activation_scale * weight_scale.
        out = out_int32.float() * (x_scale * self.weight_scale.unsqueeze(0))
        return out.reshape(*orig_shape[:-1], self.out_features)

    # Minimum tokens for int8 path (below this, overhead > benefit, and
    # cuBLAS may reject small N values).
    _INT8_MIN_TOKENS = 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Uses int8 matmul if use_int8_forward, else float."""
        if (
            self.use_int8_forward
            and x.is_cuda
            and x.reshape(-1, x.shape[-1]).shape[0] >= self._INT8_MIN_TOKENS
        ):
            return self.forward_int8(x)
        return F.linear(x, self.weight)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Override PyTorch's recursive loader for float<->int8 sync.

        Handles three cases:
        1. Float checkpoint -> int8 model: quantize float weights to int8 buffers.
        2. Int8 checkpoint -> int8 model: sync float from int8 buffers.
        3. Full checkpoint (both float + int8): load both, trust float as source.
        """
        weight_key = prefix + "weight"
        int8_key = prefix + "weight_int8"
        scale_key = prefix + "weight_scale"

        has_float = weight_key in state_dict
        has_int8 = int8_key in state_dict and scale_key in state_dict

        # Let PyTorch load whatever keys are present.
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        # Sync after loading and clean up missing_keys for synthesized representations.
        if has_float and not has_int8:
            # Case 1: Float-only checkpoint -> quantize to int8.
            self.quantize_from_float(self.weight.data)
            # Remove int8/scale from missing_keys since we synthesized them.
            for key in (int8_key, scale_key):
                if key in missing_keys:
                    missing_keys.remove(key)
        elif has_int8 and not has_float:
            # Case 2: Int8-only checkpoint -> reconstruct float.
            self.weight.data.copy_(self.dequantize())
            # Remove float weight from missing_keys since we synthesized it.
            if weight_key in missing_keys:
                missing_keys.remove(weight_key)
        elif has_float and has_int8:
            # Case 3: Both present -> float is source of truth, re-sync int8.
            self.quantize_from_float(self.weight.data)


class Int8ExpertMLP(nn.Module):
    """Two-matrix MLP expert with clipped ReLU and int8 quantization.

    Drop-in replacement for ExpertMLP. Same param names (up_proj.weight,
    down_proj.weight) for checkpoint compatibility.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
        clip_val: Clipped ReLU ceiling (default 8.0).
        use_int8_forward: If True, linear layers use int8 tensor core matmul.
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        clip_val: float = 8.0,
        use_int8_forward: bool = False,
    ) -> None:
        super().__init__()
        self.up_proj = Int8Linear(d_model, intermediate_size, use_int8_forward=use_int8_forward)
        self.down_proj = Int8Linear(intermediate_size, d_model, use_int8_forward=use_int8_forward)
        self.clip_val = clip_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: up -> clipped_relu -> down.

        Args:
            x: (..., d_model)

        Returns:
            (..., d_model)
        """
        h = self.up_proj(x)
        h = torch.clamp(torch.relu(h), max=self.clip_val)
        return self.down_proj(h)

    @classmethod
    def from_float_expert(
        cls,
        expert: nn.Module,
        clip_val: float = 8.0,
    ) -> Int8ExpertMLP:
        """Create Int8ExpertMLP from a float ExpertMLP.

        Copies weights and quantizes to int8.

        Args:
            expert: Source ExpertMLP (or any module with up_proj/down_proj).
            clip_val: Clipped ReLU ceiling.

        Returns:
            New Int8ExpertMLP with copied and quantized weights.
        """
        d_model = expert.up_proj.in_features
        intermediate = expert.up_proj.out_features
        int8_expert = cls(d_model, intermediate, clip_val=clip_val)
        int8_expert.up_proj.weight.data.copy_(expert.up_proj.weight.data)
        int8_expert.up_proj.quantize_from_float(int8_expert.up_proj.weight.data)
        int8_expert.down_proj.weight.data.copy_(expert.down_proj.weight.data)
        int8_expert.down_proj.quantize_from_float(int8_expert.down_proj.weight.data)
        return int8_expert

    def commit_to_int8(self) -> None:
        """Commit both layers to int8 lattice."""
        self.up_proj.commit_to_int8()
        self.down_proj.commit_to_int8()

    def set_int8_forward(self, enabled: bool) -> None:
        """Toggle int8 tensor core forward for both layers."""
        self.up_proj.use_int8_forward = enabled
        self.down_proj.use_int8_forward = enabled


class Int4Linear(nn.Linear):
    """Linear layer with per-channel int4 quantization buffers.

    Same design as Int8Linear but quantizes to 4-bit signed range [-8, 7]
    (16 levels). Stored as int8 tensors (PyTorch has no int4 dtype) but
    values are clamped to [-8, 7].

    4x compression vs float32, 2x compression vs int8.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
    """

    INT4_MIN = -8
    INT4_MAX = 7

    def __init__(self, in_features: int, out_features: int, use_int4_forward: bool = False) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.use_int4_forward = use_int4_forward
        # Int4 buffers stored as int8 (PyTorch has no int4 dtype).
        self.register_buffer(
            "weight_int4",
            torch.zeros(out_features, in_features, dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(out_features, dtype=torch.float32),
        )
        self.quantize_from_float(self.weight.data)

    def quantize_from_float(self, w: torch.Tensor) -> None:
        """Update int4 buffers from a float weight tensor."""
        amax = w.abs().amax(dim=1).clamp(min=1e-12)
        scale = amax / float(self.INT4_MAX)  # 7.0
        w_int4 = (w / scale.unsqueeze(1)).round().clamp(self.INT4_MIN, self.INT4_MAX).to(torch.int8)
        self.weight_int4.copy_(w_int4)
        self.weight_scale.copy_(scale)

    def dequantize(self) -> torch.Tensor:
        """Reconstruct float weights from int4 buffers."""
        return self.weight_int4.float() * self.weight_scale.unsqueeze(1)

    def commit_to_int4(self) -> None:
        """Snap .weight to int4 lattice using per-channel half-bin threshold."""
        w = self.weight.data
        dequant = self.dequantize()
        half_bin = (self.weight_scale / 2.0).unsqueeze(1)
        drift = (w - dequant).abs()
        needs_update = drift > half_bin
        if needs_update.any():
            self.quantize_from_float(w)
            self.weight.data.copy_(self.dequantize())

    def forward_int4(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using int4 weights via int8 tensor core matmul.

        Weights are int4-range [-8,7] stored as int8. Activations are
        dynamically quantized to int8. Uses torch._int_mm (same hardware
        path as int8, but weight precision is 4-bit).
        """
        orig_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        n = x_2d.shape[0]

        # Dynamic per-token activation quantization to int8.
        x_scale = x_2d.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
        x_int8 = (x_2d / x_scale).round().clamp(-128, 127).to(torch.int8)

        # Pad N for alignment.
        align = 8
        pad_n = (align - n % align) % align
        if pad_n > 0:
            x_int8 = F.pad(x_int8, (0, 0, 0, pad_n))

        # Int8 matmul with int4-range weights (stored as int8).
        wt = self.weight_int4.t().contiguous()
        out_int32 = torch._int_mm(x_int8, wt)

        if pad_n > 0:
            out_int32 = out_int32[:n]

        # Rescale.
        out = out_int32.float() * (x_scale * self.weight_scale.unsqueeze(0))
        return out.reshape(*orig_shape[:-1], self.out_features)

    _INT4_MIN_TOKENS = 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Uses int4 matmul if use_int4_forward, else float."""
        if (
            self.use_int4_forward
            and x.is_cuda
            and x.reshape(-1, x.shape[-1]).shape[0] >= self._INT4_MIN_TOKENS
        ):
            return self.forward_int4(x)
        return F.linear(x, self.weight)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        weight_key = prefix + "weight"
        int4_key = prefix + "weight_int4"
        scale_key = prefix + "weight_scale"

        has_float = weight_key in state_dict
        has_int4 = int4_key in state_dict and scale_key in state_dict

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        if has_float and not has_int4:
            self.quantize_from_float(self.weight.data)
            for key in (int4_key, scale_key):
                if key in missing_keys:
                    missing_keys.remove(key)
        elif has_int4 and not has_float:
            self.weight.data.copy_(self.dequantize())
            if weight_key in missing_keys:
                missing_keys.remove(weight_key)
        elif has_float and has_int4:
            self.quantize_from_float(self.weight.data)


class Int4ExpertMLP(nn.Module):
    """Two-matrix MLP expert with clipped ReLU and int4 quantization.

    Drop-in replacement for ExpertMLP. Same param names for checkpoint
    compatibility. 4x weight compression vs float32.

    Args:
        d_model: Input/output dimension.
        intermediate_size: Hidden dimension.
        clip_val: Clipped ReLU ceiling (default 8.0).
    """

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        clip_val: float = 8.0,
        use_int4_forward: bool = False,
    ) -> None:
        super().__init__()
        self.up_proj = Int4Linear(d_model, intermediate_size, use_int4_forward=use_int4_forward)
        self.down_proj = Int4Linear(intermediate_size, d_model, use_int4_forward=use_int4_forward)
        self.clip_val = clip_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        h = torch.clamp(torch.relu(h), max=self.clip_val)
        return self.down_proj(h)

    @classmethod
    def from_float_expert(
        cls,
        expert: nn.Module,
        clip_val: float = 8.0,
    ) -> Int4ExpertMLP:
        """Create Int4ExpertMLP from a float ExpertMLP."""
        d_model = expert.up_proj.in_features
        intermediate = expert.up_proj.out_features
        int4_expert = cls(d_model, intermediate, clip_val=clip_val)
        int4_expert.up_proj.weight.data.copy_(expert.up_proj.weight.data)
        int4_expert.up_proj.quantize_from_float(int4_expert.up_proj.weight.data)
        int4_expert.down_proj.weight.data.copy_(expert.down_proj.weight.data)
        int4_expert.down_proj.quantize_from_float(int4_expert.down_proj.weight.data)
        return int4_expert

    def commit_to_int4(self) -> None:
        """Commit both layers to int4 lattice."""
        self.up_proj.commit_to_int4()
        self.down_proj.commit_to_int4()

    def set_int4_forward(self, enabled: bool) -> None:
        """Toggle int4 tensor core forward for both layers."""
        self.up_proj.use_int4_forward = enabled
        self.down_proj.use_int4_forward = enabled
