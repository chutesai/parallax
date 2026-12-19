"""Fixed-shape EDA document resets and depthwise causal convolution.

The active context is the existing GDN2/recurrent docmask component. This
checkout exposes it as ``doc_context.current()`` (without a component arg).
All boundary decisions stay on device; only shape metadata is read in Python.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from mesh.participant.backends.spark_native.graph import doc_context


def build_resets(doc_start: torch.Tensor, T: int) -> torch.Tensor:
    """Return bool [B,T], resetting state immediately before each doc start."""
    if doc_start.ndim != 2 or doc_start.shape[1] != T:
        raise ValueError("doc_start must have shape [B,T]")
    return doc_start == torch.arange(T, device=doc_start.device, dtype=doc_start.dtype)


def current_doc_start() -> torch.Tensor | None:
    """Reuse the recurrent context; do not introduce a separate EDA switch."""
    return doc_context.current()


def causal_conv_taps(x: torch.Tensor, doc_start: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Return [B,T,C,K] taps, oldest first, with cross-document taps zeroed.

    ``x`` is [B,T,C]. Weight orientation matches PyTorch conv1d and FLA short
    convolutions. Padding and the boundary mask also exclude negative indices.
    """
    if x.ndim != 3 or doc_start.shape != x.shape[:2] or kernel_size < 1:
        raise ValueError("expected x [B,T,C], doc_start [B,T], kernel_size >= 1")
    taps = F.pad(x.transpose(1, 2), (kernel_size - 1, 0)).unfold(-1, kernel_size, 1)
    taps = taps.permute(0, 2, 1, 3)
    positions = torch.arange(x.shape[1], device=x.device)[:, None]
    offsets = torch.arange(1 - kernel_size, 1, device=x.device)[None, :]
    valid = (positions + offsets >= doc_start[..., None]) & (positions + offsets >= 0)
    return torch.where(valid[:, :, None, :], taps, 0)


def causal_conv_reset(x: torch.Tensor, weight: torch.Tensor, doc_start: torch.Tensor,
                      bias: torch.Tensor | None = None) -> torch.Tensor:
    """Depthwise causal convolution [B,T,C], before activation.

    Accept weights [C,K] (FLA) or [C,1,K] (PyTorch). E1 applies the same
    activation as its unmasked convolution after this helper returns.
    """
    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight[:, 0]
    if weight.ndim != 2 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must have shape [C,K] or [C,1,K]")
    out = (causal_conv_taps(x, doc_start, weight.shape[-1]) * weight[None, None]).sum(-1)
    return out if bias is None else out + bias
