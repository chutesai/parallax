"""Python entry point for the SM120 grouped GEMM with a fused rank-R LoRA epilogue.

Mirrors ``mesh/model/cutlass_grouped_expert.py`` (the loader at lines 57-117 and
the call wrapper at lines 269-301) so that the two can be swapped one for one.

The fused kernel replaces this two-step sequence:

    base = grouped_mxfp8_fp4_forward_quantized(...)          # D = alpha_e * acc
    out  = grouped_bf16_product_difference(x, a, b, aa, ab,   # out = base + s*(...)
                                           seed=base, scale=s)

with a single launch whose epilogue is

    D = alpha_e * acc + scale * (U_live @ B_live^T - U_anchor @ B_anchor^T)

``U_live`` / ``U_anchor`` are the ``[total_rows, rank]`` coordinate slabs that
``triton_ternary_native.grouped_bf16_pair_coordinates`` already produces; this
module does not compute them.
"""

from __future__ import annotations

import os
import sys
import threading
from hashlib import sha256
from pathlib import Path

import torch

_EXTENSIONS: dict[object, object] = {}
_LOAD_ERRORS: dict[object, Exception] = {}
_LOAD_LOCK = threading.Lock()

_SOURCE = Path(__file__).with_name("csrc") / os.environ.get(
    "MESH_LORA_SRC", "sm120_grouped_mxfp8_fp4_lora_v2.cu"
)


def _load_extension(lora_rank: int = 16):
    """Build/load the extension specialised for a compile-time LoRA rank."""
    lora_rank = int(lora_rank)
    _key = (str(_SOURCE), lora_rank, os.environ.get("MESH_LORA_EXTRA_FLAGS", ""))
    extension = _EXTENSIONS.get(_key)
    if extension is not None:
        return extension
    load_error = _LOAD_ERRORS.get(_key)
    if load_error is not None:
        raise RuntimeError(
            f"SM120 CUTLASS fused-LoRA extension (rank {lora_rank}) "
            "previously failed"
        ) from load_error
    with _LOAD_LOCK:
        extension = _EXTENSIONS.get(_key)
        if extension is not None:
            return extension
        try:
            from torch.utils.cpp_extension import load

            cutlass_root = Path(
                os.environ.get("CUTLASS_ROOT", "/opt/parallax/cutlass")
            )
            if not (cutlass_root / "include" / "cutlass" / "cutlass.h").is_file():
                raise FileNotFoundError(
                    f"CUTLASS 4.5 source tree not found at {cutlass_root}"
                )
            # The row-scale epilogue leaf is a header: hash it with the source so
            # an edit to it produces a new extension name (and a rebuild).
            row_scale_header = _SOURCE.with_name("sm120_row_scale.cuh")
            digest = sha256(_SOURCE.read_bytes() + row_scale_header.read_bytes()).hexdigest()[:12]
            interpreter_bin = str(Path(sys.prefix) / "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if interpreter_bin not in path_entries:
                os.environ["PATH"] = os.pathsep.join((interpreter_bin, *path_entries))
            os.environ.setdefault("CXX", "/usr/bin/g++")
            extension = load(
                name=f"mesh_{_SOURCE.stem}_r{lora_rank}_{digest}",
                sources=[str(_SOURCE)],
                extra_include_paths=[
                    str(cutlass_root / "include"),
                    str(cutlass_root / "tools" / "util" / "include"),
                ],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[
                    "-O3",
                    "-ccbin=/usr/bin/g++",
                    "--generate-code=arch=compute_120f,code=sm_120f",
                    "--expt-relaxed-constexpr",
                    "-ftemplate-backtrace-limit=0",
                    "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
                    f"-DMESH_LORA_RANK={lora_rank}",
                    *[f for f in os.environ.get("MESH_LORA_EXTRA_FLAGS", "").split() if f],
                ],
                verbose=os.environ.get("MESH_CUTLASS_VERBOSE", "0") == "1",
            )
            _EXTENSIONS[_key] = extension
        except Exception as exc:  # noqa: BLE001 - preserve compiler diagnostics
            _LOAD_ERRORS[_key] = exc
            raise
    return extension


def preload(lora_rank: int = 16) -> bool:
    """Build and load before entering a timed region."""
    _load_extension(lora_rank)
    return True


def grouped_mxfp8_fp4_lora_forward_quantized(
    quantized: torch.Tensor,
    swizzled_scales: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    live_coordinates: torch.Tensor,
    anchor_coordinates: torch.Tensor,
    second_live: torch.Tensor,
    second_anchor: torch.Tensor,
    *,
    output_features: int,
    lora_scale: float = 1.0,
    lora_transposed: bool = False,
    max_rows_per_group: int = 8192,
    weight_scales: torch.Tensor | None = None,
    zero_unwritten_rows: bool = False,
    ragged_scales: bool = False,
) -> torch.Tensor:
    """Run the grouped GEMM with the rank-R product difference fused in.

    Parameters
    ----------
    live_coordinates, anchor_coordinates
        ``[total_rows, rank]`` BF16, row-sorted the same way ``quantized`` is.
        These are the outputs of ``grouped_bf16_pair_coordinates``.
    second_live, second_anchor
        ``[E, N, rank]`` when ``lora_transposed`` is False, ``[E, rank, N]``
        when it is True -- matching ``triton_ternary_native.py:3347``.
    lora_scale
        Scalar multiplying the whole product difference. It does *not* scale the
        accumulator; ``alphas`` does that, and only that.
    """
    from mesh.model.cutlass_grouped_expert import unit_mxfp4_weight_scales

    k = int(quantized.shape[1])
    if weight_scales is None:
        weight_scales = unit_mxfp4_weight_scales(
            output_features, k, device=quantized.device
        )
    rank = int(live_coordinates.shape[1])
    extension = _load_extension(rank)
    return extension.grouped_mxfp8_fp4_lora_forward(
        quantized,
        swizzled_scales,
        packed_weights,
        weight_scales,
        alphas.float().contiguous(),
        offsets.to(dtype=torch.long).contiguous(),
        counts.to(dtype=torch.long).contiguous(),
        live_coordinates.contiguous(),
        anchor_coordinates.contiguous(),
        second_live.contiguous(),
        second_anchor.contiguous(),
        float(lora_scale),
        bool(lora_transposed),
        int(output_features),
        int(max_rows_per_group),
        bool(zero_unwritten_rows),
        bool(ragged_scales),
    )


def grouped_mxfp8_fp4_lora_forward(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    live_coordinates: torch.Tensor,
    anchor_coordinates: torch.Tensor,
    second_live: torch.Tensor,
    second_anchor: torch.Tensor,
    *,
    output_features: int,
    lora_scale: float = 1.0,
    lora_transposed: bool = False,
    max_rows_per_group: int = 8192,
    weight_scales: torch.Tensor | None = None,
    row_ids: torch.Tensor | None = None,
    row_group_ids: torch.Tensor | None = None,
    relu2: bool = False,
    relu2_grad_gate: torch.Tensor | None = None,
    materialized_transform_out: torch.Tensor | None = None,
    proven_max_rows_per_group: int | None = None,
    zero_unwritten_rows: bool = False,
    column_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize ``x``, then run the fused kernel. Mirrors the stock wrapper."""
    from mesh.model.cutlass_grouped_expert import _safe_group_row_capacity
    from mesh.model.triton_ternary_native import (
        quantize_grouped_rows_mxfp8_cutlass,
    )

    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("x must be a two-dimensional floating-point tensor")
    if max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be divisible by 128")
    rows = int(row_ids.numel()) if row_ids is not None else int(x.shape[0])
    capacity_rows = (
        rows if proven_max_rows_per_group is None else int(proven_max_rows_per_group)
    )
    max_rows_per_group = _safe_group_row_capacity(capacity_rows, max_rows_per_group)
    ragged_scales = os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1"
    quantized, swizzled_scales = quantize_grouped_rows_mxfp8_cutlass(
        x,
        offsets,
        counts,
        max_rows_per_group=max_rows_per_group,
        ragged_scales=ragged_scales,
        row_ids=row_ids,
        row_group_ids=row_group_ids,
        relu2=relu2,
        relu2_grad_gate=relu2_grad_gate,
        materialized_transform_out=materialized_transform_out,
        column_scales=column_scales,
    )
    return grouped_mxfp8_fp4_lora_forward_quantized(
        quantized,
        swizzled_scales,
        packed_weights,
        alphas,
        offsets,
        counts,
        live_coordinates,
        anchor_coordinates,
        second_live,
        second_anchor,
        output_features=output_features,
        lora_scale=lora_scale,
        lora_transposed=lora_transposed,
        max_rows_per_group=max_rows_per_group,
        weight_scales=weight_scales,
        zero_unwritten_rows=zero_unwritten_rows,
        ragged_scales=ragged_scales,
    )
