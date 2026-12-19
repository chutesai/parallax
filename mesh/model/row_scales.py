"""Shared row-scale geometry. Wire values are FP16; execution uses FP32."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch


def enabled() -> bool:
    return os.environ.get("MESH_TERNARY_ROW_SCALES", "0").strip() == "1"


@dataclass(frozen=True)
class QuantizerFormat:
    """The generation-sealed quantizer format every box, relay (genesis
    recreation from the seed), export/promotion host and bench loader must
    share bit for bit: per-output-row fp16 scales vs two scalars, and the
    selected ternary sparsity pattern. Read from the sealed env ONCE at a call site and
    passed explicitly to `moe_offload._ternary_quantize_master`."""

    row_scales: bool = False
    ternary_24: bool = False
    ternary_24_pattern: str = "pair8"

    @classmethod
    def sealed(cls) -> "QuantizerFormat":
        from mesh.model.federated_relora import _ternary_24_pattern
        return cls(
            ternary_24_pattern=_ternary_24_pattern(),
            row_scales=enabled(),
            ternary_24=os.environ.get("MESH_TERNARY_24", "0").strip() == "1",
        )


def broadcast(alpha: torch.Tensor) -> torch.Tensor:
    """One projection's scalar or output-row vector, for [out, in] weights."""
    return alpha if alpha.ndim == 0 else alpha.unsqueeze(-1)


def flatten(values, *, device=None, row_scales=False) -> torch.Tensor:
    if not row_scales:
        return torch.tensor(values, dtype=torch.float32, device=device)
    return torch.cat([torch.as_tensor(a, device=device).reshape(-1) for a in values]).half()


def initialize_state(state) -> None:
    """Allocate stable scale banks before graph capture, preserving old bases."""
    if not enabled() and state.a_up.ndim != 2:
        return
    if state.a_gate is not None:
        raise ValueError("row-scale format supports up/down only (no gate projection)")
    if state.a_up.ndim == 2:
        return
    state.a_up = state.a_up[:, None].expand(-1, state.inter).half().float().contiguous()
    state.a_dn = state.a_dn[:, None].expand(-1, state.d_in).half().float().contiguous()


SCALE_CHUNK_ROWS = 2048


def scale_grouped_input(x, scales, offsets, counts, *, row_ids=None,
                        relu2=False, grad_gate=None, chunk_rows=SCALE_CHUNK_ROWS):
    """Scale grouped rows by their group's per-column scale (fp32 math), for
    the Triton fallback dgrad path and the sparse wrapper's output side. The
    production CUTLASS path fuses this into the MXFP8 quantizer instead.

    Rows are processed in ``chunk_rows`` slabs so the fp32 temporaries are
    bounded by ``chunk_rows x K x 4`` bytes regardless of the routed row count
    (T2 review I2); the result is one ``[rows, K]`` tensor in ``x.dtype``. All
    indexing is device-side and thus executes again on graph replay. Padding
    rows are explicitly zeroed rather than charged to a neighboring expert.
    """
    total = int(row_ids.numel()) if row_ids is not None else int(x.shape[0])
    out = torch.empty((total, x.shape[1]), dtype=x.dtype, device=x.device)
    offsets = offsets.contiguous()
    ends = offsets + counts
    chunk = max(1, int(chunk_rows))
    for start in range(0, total, chunk):
        stop = min(total, start + chunk)
        rows = torch.arange(start, stop, device=x.device)
        groups = torch.searchsorted(offsets, rows, right=True).sub_(1).clamp_min_(0)
        valid = rows < ends[groups]
        source = rows if row_ids is None else row_ids[start:stop]
        values = x.index_select(0, source).float()
        if relu2:
            values = values.relu().square()
        if grad_gate is not None:
            values = values * (2 * grad_gate.index_select(0, source).float().relu())
        values = values * scales.index_select(0, groups).float()
        values.masked_fill_(~valid[:, None], 0)
        out[start:stop] = values.to(x.dtype)
    return out
