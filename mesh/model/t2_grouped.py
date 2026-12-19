"""SM120 grouped MXFP8 x ternary-2bit GEMM (weights expanded in registers).

Opt-in replacement (MESH_T2_GROUPED=1) for the staged path "2-bit bank -> E2M1 global
expansion (or expansion cache) -> CUTLASS MXFP8 x MXFP4 grouped GEMM": the kernel reads the
resident 2-bit bank directly in both orientations, so the expansion kernels, the expansion
scratch and the MESH_OFFLOAD_CUTLASS_STAGED_CACHE copies are all unnecessary. Same products bitwise (ternary values and unit
weight scales are exact in e4m3 and e2m1); fp32 accumulation order may differ from CUTLASS.
See mesh/model/csrc/sm120_t2_grouped.cu for the kernel and layout.
"""
from __future__ import annotations

import os
import sys
import threading
from hashlib import sha256
from pathlib import Path

import torch

_EXT = None
_LOCK = threading.Lock()


def t2_enabled() -> bool:
    return os.environ.get("MESH_T2_GROUPED", "0") == "1"


def load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _LOCK:
        if _EXT is not None:
            return _EXT
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("csrc") / "sm120_t2_grouped.cu"
        digest = sha256(source.read_bytes()).hexdigest()[:12]
        interpreter_bin = str(Path(sys.prefix) / "bin")
        if interpreter_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = os.pathsep.join((interpreter_bin, os.environ.get("PATH", "")))
        os.environ.setdefault("CXX", "/usr/bin/g++")
        _EXT = load(
            name=f"mesh_sm120_t2_grouped_{digest}",
            sources=[str(source)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=[
                "-O3",
                "-ccbin=/usr/bin/g++",
                "--generate-code=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            verbose=os.environ.get("MESH_T2_VERBOSE", "0") == "1",
        )
    return _EXT


def t2_grouped_gemm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    bank: torch.Tensor,
    transposed: bool,
    direct_map,
    launch_tiles: int,
    n: int,
    *,
    row_scale: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    lora: tuple | None = None,
    lora_scale: float = 1.0,
    ragged: bool = True,
    max_rows_per_group: int = 16384,
    out: torch.Tensor | None = None,
    next_first: tuple[torch.Tensor, torch.Tensor] | None = None,
    next_scale_bytes: int | None = None,
):
    """With ``next_first=(first_live [E,16,N], first_anchor [E,16,N])`` (forward LoRA up projection only) the
    epilogue also emits the down projection's operand: returns (y, hq, hs, live_coords, anchor_coords), where
    hq/hs are MXFP8 bytes/scales of h = bf16(relu(y)^2) (same arithmetic and layout as the fused quantizer with
    RELU2) and the coordinates are h @ first^T (fp32, fixed-order reduction, bf16 out)."""
    """xq [rows, K] e4m3 bytes + swizzled scales xs (fused quantizer layout); bank = the resident
    2-bit bank of the STORED projection S ([E, Ks/4, Ns], pack_ternary_2bit_kmajor); the GEMM uses
    W = S (transposed=False) or W = S^T (transposed=True); direct_map = (active, offsets, counts,
    tile_ends) from build_group_tile_direct(block_m=64)."""
    active, offsets, counts, tile_ends = (t.to(torch.int64).contiguous() for t in direct_map)
    xq = (xq.view(torch.uint8) if xq.dtype != torch.uint8 else xq).contiguous()
    xs = xs.contiguous()
    u_live = u_anch = b_live = b_anch = None
    if lora is not None:
        u_live, u_anch, b_live, b_anch = (t.contiguous() for t in lora)
    ext = load_extension()
    hq = hs = fa_live = fa_anch = coord_part = None
    if next_first is not None:
        rows = int(xq.shape[0])
        fa_live, fa_anch = (t.contiguous() for t in next_first)
        hq = torch.empty((rows, int(n)), dtype=torch.uint8, device=xq.device)
        hs = torch.empty((int(next_scale_bytes),), dtype=torch.uint8, device=xq.device)
        coord_part = torch.empty((int(n) // 256, rows, 32), dtype=torch.float32, device=xq.device)
    y = ext.t2_grouped_gemm(
        xq,
        xs,
        bank,
        bool(transposed),
        active,
        offsets,
        counts,
        tile_ends,
        int(launch_tiles),
        int(n),
        row_scale.float().contiguous() if row_scale is not None else None,
        alpha.float().contiguous() if alpha is not None else None,
        u_live,
        u_anch,
        b_live,
        b_anch,
        float(lora_scale),
        bool(ragged),
        int(max_rows_per_group),
        out,
        hq,
        hs,
        fa_live,
        fa_anch,
        coord_part,
    )
    if next_first is None:
        return y
    live, anchor = ext.t2_reduce_coords(coord_part)
    return y, hq, hs, live, anchor
