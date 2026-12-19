"""M2RNN recurrent mixer wrapper.

The production path uses the official OpenLM/XMA M2RNN implementation when it
is available on the training node.  The wrapper keeps the same residual-layer
contract as the other mixers in this repo: input hidden states in, residual
hidden states out.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps).to(x.dtype)
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


class M2RNNLayer(nn.Module):
    """Paper-style M2RNN block with an internal pre-norm residual wrapper."""

    def __init__(
        self,
        d_model: int,
        *,
        key_head_dim: int = 64,
        value_head_dim: int = 16,
        num_heads: int | None = None,
        kernel_size: int = 4,
        gradient_clipping: float | None = 1.0,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.key_head_dim = int(key_head_dim)
        self.value_head_dim = int(value_head_dim)
        self.num_heads = int(num_heads or max(1, d_model // value_head_dim))
        self.kernel_size = int(kernel_size)
        self.gradient_clipping = gradient_clipping
        self.norm = _RMSNorm(d_model)
        self._impl_kind = "lm_engine"

        try:
            from lm_engine.hf_models.modeling_utils.sequence_mixer_blocks.m2rnn import (
                M2RNN as _LMM2RNN,
            )

            self.m2rnn = _LMM2RNN(
                input_size=d_model,
                k_head_dim=self.key_head_dim,
                v_head_dim=self.value_head_dim,
                output_size=d_model,
                num_q_heads=1,
                num_k_heads=1,
                num_v_heads=self.num_heads,
                num_f_heads=self.num_heads,
                num_g_heads=self.num_heads,
                num_weight_heads=self.num_heads,
                use_residual=use_residual,
                kernel_size=self.kernel_size,
                activation_function="silu" if self.kernel_size > 0 else None,
                add_bias=False,
                gradient_clipping=gradient_clipping,
                initializer_range=0.02,
                m_width=1.0,
                init_method="normal",
                normalization_function="rmsnorm",
                A_init_min=0.0,
                A_init_max=16.0,
                dt_init_min=0.001,
                dt_init_max=0.1,
                dt_init_floor=1e-4,
                num_layers=1,
                layer_idx=0,
                use_depth_scaled_init=True,
                use_padding_free_transformer=False,
            )
        except Exception:
            self._impl_kind = "xma"
            try:
                from xma import M2RNN as _XMAM2RNN
            except Exception as exc:
                raise RuntimeError(
                    "M2RNNLayer requires either lm-engine or accelerated-model-architectures "
                    "on PYTHONPATH. On the training node set PYTHONPATH to include "
                    "/opt/parallax/lm-engine and /opt/parallax/accelerated-model-architectures."
                ) from exc

            self.m2rnn = _XMAM2RNN(
                input_size=d_model,
                key_head_dim=self.key_head_dim,
                value_head_dim=self.value_head_dim,
                output_size=d_model,
                num_query_heads=1,
                num_key_heads=1,
                num_value_heads=self.num_heads,
                num_forget_input_heads=self.num_heads,
                num_weight_heads=self.num_heads,
                add_bias=False,
                gradient_clipping=gradient_clipping,
            )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        h = self.norm(x)
        if self._impl_kind == "lm_engine":
            y = self.m2rnn(h, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
            return x + y

        y, _state = self.m2rnn(
            input=h,
            input_state=None,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return x + y
