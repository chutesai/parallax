"""SM120 CUTLASS grouped expert kernels.

The extension is opt-in while its numerical contract is being validated. It
uses CUTLASS 4.5's native MXFP8 x MXFP4 grouped tensor-core mainloop with FP32
accumulation and a BF16 epilogue.
"""

from __future__ import annotations

import os
import sys
import threading
from hashlib import sha256
from pathlib import Path

import torch

from mesh.model.triton_ternary_native import (
    quantize_rows_mxfp4,
    quantize_grouped_rows_mxfp8_cutlass,
    swizzle_grouped_mxfp8_scales,
)

_EXTENSIONS: dict[str, object] = {}
_LOAD_ERRORS: dict[str, Exception] = {}
_WGRAD_EXTENSION: object | None = None
_WGRAD_LOAD_ERROR: Exception | None = None
_LOAD_LOCK = threading.Lock()


def _safe_group_row_capacity(
    rows: int,
    requested: int,
) -> int:
    """Return a synchronization-free capacity that cannot overlap groups."""
    if rows <= 0:
        raise ValueError("grouped CUTLASS GEMM requires at least one row")
    return max(int(requested), ((int(rows) + 127) // 128) * 128)


def _scale_storage_bytes(rows: int, k: int) -> int:
    if rows <= 0 or rows % 128 or k <= 0 or k % 128:
        raise ValueError("rows and K must be positive multiples of 128")
    return (rows // 128) * ((k // 32 + 3) // 4) * 512


def unit_mxfp4_weight_scales(n: int, k: int, *, device: torch.device) -> torch.Tensor:
    """Return CUTLASS-swizzled unit UE8M0 scales for an MXFP4 weight."""
    return torch.full(
        (_scale_storage_bytes(n, k),),
        127,
        dtype=torch.uint8,
        device=device,
    )


def _load_extension(activation_format: str = "mxfp8"):
    if activation_format not in {"mxfp8", "mxfp4"}:
        raise ValueError(f"unsupported CUTLASS activation format {activation_format!r}")
    extension = _EXTENSIONS.get(activation_format)
    if extension is not None:
        return extension
    load_error = _LOAD_ERRORS.get(activation_format)
    if load_error is not None:
        raise RuntimeError(
            f"SM120 CUTLASS {activation_format} extension previously failed"
        ) from load_error
    with _LOAD_LOCK:
        extension = _EXTENSIONS.get(activation_format)
        if extension is not None:
            return extension
        try:
            from torch.utils.cpp_extension import load

            source = Path(__file__).with_name("csrc") / "sm120_grouped_mxfp8_fp4.cu"
            cutlass_root = Path(
                os.environ.get("CUTLASS_ROOT", "/opt/parallax/cutlass")
            )
            if not (cutlass_root / "include" / "cutlass" / "cutlass.h").is_file():
                raise FileNotFoundError(
                    f"CUTLASS 4.5 source tree not found at {cutlass_root}"
                )
            # The row-scale epilogue leaf is a header: hash it with the source so
            # an edit to it produces a new extension name (and a rebuild).
            row_scale_header = source.with_name("sm120_row_scale.cuh")
            digest = sha256(source.read_bytes() + row_scale_header.read_bytes()).hexdigest()[:12]
            interpreter_bin = str(Path(sys.prefix) / "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if interpreter_bin not in path_entries:
                os.environ["PATH"] = os.pathsep.join((interpreter_bin, *path_entries))
            os.environ.setdefault("CXX", "/usr/bin/g++")
            activation_macro = (
                ["-DMESH_ACTIVATION_MXFP4=1"]
                if activation_format == "mxfp4"
                else []
            )
            extension = load(
                name=f"mesh_sm120_grouped_{activation_format}_fp4_{digest}",
                sources=[str(source)],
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
                    *activation_macro,
                ],
                verbose=os.environ.get("MESH_CUTLASS_VERBOSE", "0") == "1",
            )
            _EXTENSIONS[activation_format] = extension
        except Exception as exc:  # noqa: BLE001 - preserve compiler diagnostics
            _LOAD_ERRORS[activation_format] = exc
            raise
    return extension


def _load_wgrad_extension():
    global _WGRAD_EXTENSION, _WGRAD_LOAD_ERROR
    if _WGRAD_EXTENSION is not None:
        return _WGRAD_EXTENSION
    if _WGRAD_LOAD_ERROR is not None:
        raise RuntimeError(
            "SM120 CUTLASS BF16 wgrad extension previously failed"
        ) from _WGRAD_LOAD_ERROR
    with _LOAD_LOCK:
        if _WGRAD_EXTENSION is not None:
            return _WGRAD_EXTENSION
        try:
            from torch.utils.cpp_extension import load

            source = (
                Path(__file__).with_name("csrc")
                / "sm120_grouped_bf16_wgrad.cu"
            )
            cutlass_root = Path(
                os.environ.get("CUTLASS_ROOT", "/opt/parallax/cutlass")
            )
            if not (cutlass_root / "include" / "cutlass" / "cutlass.h").is_file():
                raise FileNotFoundError(
                    f"CUTLASS 4.5 source tree not found at {cutlass_root}"
                )
            digest = sha256(source.read_bytes()).hexdigest()[:12]
            interpreter_bin = str(Path(sys.prefix) / "bin")
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if interpreter_bin not in path_entries:
                os.environ["PATH"] = os.pathsep.join(
                    (interpreter_bin, *path_entries)
                )
            os.environ.setdefault("CXX", "/usr/bin/g++")
            _WGRAD_EXTENSION = load(
                name=f"mesh_sm120_grouped_bf16_wgrad_{digest}",
                sources=[str(source)],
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
                ],
                verbose=os.environ.get("MESH_CUTLASS_VERBOSE", "0") == "1",
            )
        except Exception as exc:  # noqa: BLE001 - preserve compiler diagnostics
            _WGRAD_LOAD_ERROR = exc
            raise
    return _WGRAD_EXTENSION


def grouped_bf16_wgrad(
    left: torch.Tensor,
    right: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    max_rows_per_group: int,
) -> torch.Tensor:
    """Compute ragged per-group ``left.T @ right`` with CUTLASS."""
    if (
        left.ndim != 2
        or right.ndim != 2
        or left.dtype != torch.bfloat16
        or right.dtype != torch.bfloat16
    ):
        raise TypeError("CUTLASS grouped wgrad requires rank-2 BF16 inputs")
    if left.shape[0] != right.shape[0]:
        raise ValueError("CUTLASS grouped wgrad input rows must match")
    return _load_wgrad_extension().grouped_bf16_wgrad(
        left.contiguous(),
        right.contiguous(),
        offsets.to(dtype=torch.long).contiguous(),
        counts.to(dtype=torch.long).contiguous(),
        int(max_rows_per_group),
    )


def grouped_mxfp8_fp4_forward(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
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
    """Quantize ``x`` and run the native SM120 grouped expert GEMM."""
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("x must be a two-dimensional floating-point tensor")
    if max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be divisible by 128")
    rows = int(row_ids.numel()) if row_ids is not None else int(x.shape[0])
    capacity_rows = (
        rows
        if proven_max_rows_per_group is None
        else int(proven_max_rows_per_group)
    )
    max_rows_per_group = _safe_group_row_capacity(
        capacity_rows, max_rows_per_group
    )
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
    k = int(x.shape[1])
    if weight_scales is None:
        weight_scales = unit_mxfp4_weight_scales(
            output_features, k, device=x.device
        )
    return grouped_mxfp8_fp4_forward_quantized(
        quantized,
        swizzled_scales,
        packed_weights,
        alphas,
        offsets,
        counts,
        output_features=output_features,
        max_rows_per_group=max_rows_per_group,
        weight_scales=weight_scales,
        zero_unwritten_rows=zero_unwritten_rows,
        ragged_scales=ragged_scales,
    )


def grouped_mxfp8_fp4_forward_quantized(
    quantized: torch.Tensor,
    swizzled_scales: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    max_rows_per_group: int = 8192,
    weight_scales: torch.Tensor | None = None,
    zero_unwritten_rows: bool = False,
    ragged_scales: bool = False,
) -> torch.Tensor:
    """Run CUTLASS from an already-quantized and swizzled activation."""
    k = int(quantized.shape[1])
    if weight_scales is None:
        weight_scales = unit_mxfp4_weight_scales(
            output_features, k, device=quantized.device
        )
    return _load_extension().grouped_mxfp8_fp4_forward(
        quantized,
        swizzled_scales,
        packed_weights,
        weight_scales,
        alphas.float().contiguous(),
        offsets.to(dtype=torch.long).contiguous(),
        counts.to(dtype=torch.long).contiguous(),
        output_features,
        max_rows_per_group,
        bool(zero_unwritten_rows),
        bool(ragged_scales),
    )


def grouped_mxfp4_fp4_forward(
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    max_rows_per_group: int = 8192,
    weight_scales: torch.Tensor | None = None,
    row_ids: torch.Tensor | None = None,
    proven_max_rows_per_group: int | None = None,
    zero_unwritten_rows: bool = False,
) -> torch.Tensor:
    """Quantize ``x`` to MXFP4 and run native SM120 MXFP4 x MXFP4."""
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("x must be a two-dimensional floating-point tensor")
    if max_rows_per_group % 128:
        raise ValueError("max_rows_per_group must be divisible by 128")
    rows = int(row_ids.numel()) if row_ids is not None else int(x.shape[0])
    capacity_rows = (
        rows
        if proven_max_rows_per_group is None
        else int(proven_max_rows_per_group)
    )
    max_rows_per_group = _safe_group_row_capacity(
        capacity_rows, max_rows_per_group
    )
    quantized, compact_scales = quantize_rows_mxfp4(x, row_ids)
    swizzled_scales = swizzle_grouped_mxfp8_scales(
        compact_scales,
        offsets,
        counts,
        max_rows_per_group=max_rows_per_group,
    )
    return grouped_mxfp4_fp4_forward_quantized(
        quantized,
        swizzled_scales,
        packed_weights,
        alphas,
        offsets,
        counts,
        output_features=output_features,
        max_rows_per_group=max_rows_per_group,
        weight_scales=weight_scales,
        zero_unwritten_rows=zero_unwritten_rows,
    )


def grouped_mxfp4_fp4_forward_quantized(
    quantized: torch.Tensor,
    swizzled_scales: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    max_rows_per_group: int = 8192,
    weight_scales: torch.Tensor | None = None,
    zero_unwritten_rows: bool = False,
) -> torch.Tensor:
    """Run CUTLASS from packed MXFP4 activations and swizzled scales."""
    logical_k = int(quantized.shape[1]) * 2
    if weight_scales is None:
        weight_scales = unit_mxfp4_weight_scales(
            output_features, logical_k, device=quantized.device
        )
    return _load_extension("mxfp4").grouped_mxfp4_fp4_forward(
        quantized,
        swizzled_scales,
        packed_weights,
        weight_scales,
        alphas.float().contiguous(),
        offsets.to(dtype=torch.long).contiguous(),
        counts.to(dtype=torch.long).contiguous(),
        output_features,
        max_rows_per_group,
        bool(zero_unwritten_rows),
        False,
    )


def preload_sm120_cutlass_extension(activation_format: str = "mxfp8") -> bool:
    """Build and load the extension before entering a timed region."""
    _load_extension(activation_format)
    return True


def dequantize_grouped_rows_mxfp8_cutlass(
    quantized: torch.Tensor,
    swizzled_scales: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    k: int,
    max_rows_per_group: int,
    ragged_scales: bool = False,
) -> torch.Tensor:
    """Reference inverse of ``quantize_grouped_rows_mxfp8_cutlass`` (pure torch,
    for qualification only): the E4M3 bytes times ``2**exponent`` from the
    CUTLASS-swizzled scale layout the Triton quantizer writes (128-row x
    4-k-group tiles of 512 bytes, ``(outer % 32) * 16 + (outer // 32) * 4 +
    inner`` inside a tile, one segment per group). Rows outside every group's
    count come back as zeros."""
    rows = int(quantized.shape[0])
    if quantized.shape[1] != k or k % 128:
        raise ValueError("quantized rows must be [rows, K] with K % 128 == 0")
    k_groups = k // 32
    col_tiles = (k_groups + 3) // 4
    scale_row_tile_bytes = col_tiles * 512
    segment_bytes = (int(max_rows_per_group) // 128) * scale_row_tile_bytes
    device = quantized.device
    values = quantized.view(torch.float8_e4m3fn).float()
    out = torch.zeros(rows, k, dtype=torch.float32, device=device)
    scales = swizzled_scales.to(torch.int64)
    j = torch.arange(k_groups, device=device)
    for e in range(int(offsets.numel())):
        start, count = int(offsets[e]), int(counts[e])
        if count <= 0:
            continue
        stop = min(rows, start + count)
        local = torch.arange(stop - start, device=device)
        base = (((start + 127) // 128 + e) * scale_row_tile_bytes) if ragged_scales else e * segment_bytes
        tile = 512 * ((local // 128)[:, None] * col_tiles + (j // 4)[None, :])
        outer = local % 128
        index = base + tile + ((outer % 32) * 16 + (outer // 32) * 4)[:, None] + (j % 4)[None, :]
        exponent = scales[index] - 127
        scale = torch.exp2(exponent.float())
        out[start:stop] = (values[start:stop].reshape(stop - start, k_groups, 32) * scale[:, :, None]).reshape(stop - start, k)
    return out
