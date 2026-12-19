"""Int8 per-channel symmetric weight quantization for expert transport.

Extracted from mesh/utils/compression.py for the production wire format.
"""

from __future__ import annotations

import torch


def quantize_expert_weights_int8(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Quantize expert weight state_dict to int8 (per-channel symmetric).

    Returns {name: (int8_tensor, scale_tensor)} where scale is per output-row.
    """
    quantized = {}
    for name, w in state_dict.items():
        if w.ndim < 2:
            quantized[name] = (w.clone(), torch.tensor(1.0))
            continue
        amax = w.abs().amax(dim=1).clamp(min=1e-12)
        scale = amax / 127.0
        w_int8 = (w / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
        quantized[name] = (w_int8, scale)
    return quantized


def dequantize_expert_weights_int8(
    quantized: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Dequantize int8 expert weights back to float."""
    state_dict = {}
    for name, (w_int8, scale) in quantized.items():
        if w_int8.dtype != torch.int8:
            state_dict[name] = w_int8.clone()
            continue
        if w_int8.ndim < 2:
            state_dict[name] = w_int8.float()
            continue
        state_dict[name] = w_int8.float() * scale.unsqueeze(1)
    return state_dict


def quantize_int8_to_bytes(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Quantize expert weights and serialize to bytes for wire transport.

    Returns raw bytes: for each param in sorted order:
        [4B name_len][name_utf8][4B ndim][4B*ndim shape][int8_data][float32_scales]
    """
    import struct

    quantized = quantize_expert_weights_int8(state_dict)
    parts = []
    for name in sorted(quantized.keys()):
        w_int8, scale = quantized[name]
        name_bytes = name.encode("utf-8")
        parts.append(struct.pack("<I", len(name_bytes)))
        parts.append(name_bytes)
        parts.append(struct.pack("<I", w_int8.ndim))
        for s in w_int8.shape:
            parts.append(struct.pack("<I", s))
        # Contiguous int8 data
        parts.append(w_int8.contiguous().numpy().tobytes())
        # Per-row scales as float32
        parts.append(scale.contiguous().float().numpy().tobytes())
    return b"".join(parts)


def dequantize_bytes_to_state_dict(data: bytes) -> dict[str, torch.Tensor]:
    """Deserialize int8 weight bytes back to float state_dict."""
    import struct
    import numpy as np

    offset = 0
    state_dict = {}
    while offset < len(data):
        name_len = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len

        ndim = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        shape = []
        for _ in range(ndim):
            shape.append(struct.unpack_from("<I", data, offset)[0])
            offset += 4

        numel = 1
        for s in shape:
            numel *= s
        w_int8 = torch.from_numpy(
            np.frombuffer(data[offset : offset + numel], dtype=np.int8).copy()
        ).reshape(shape)
        offset += numel

        if ndim >= 2:
            n_scales = shape[0]
        else:
            n_scales = 1
        scale = torch.from_numpy(
            np.frombuffer(data[offset : offset + n_scales * 4], dtype=np.float32).copy()
        )
        offset += n_scales * 4

        if w_int8.dtype != torch.int8 or ndim < 2:
            state_dict[name] = w_int8.float()
        else:
            state_dict[name] = w_int8.float() * scale.unsqueeze(1)

    return state_dict
