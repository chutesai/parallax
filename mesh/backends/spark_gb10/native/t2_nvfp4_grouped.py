"""SM121 single-launch grouped NVFP4 x 2-bit in-register ternary MoE expert engine (v3).

Includes device-side saturation & nonfinite telemetry (zero hot-path host sync) and
end-to-end NaN/Inf propagation via tscale_pair poisoning.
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
_TELEMETRY_BUFS: dict[int, torch.Tensor] = {}
_TOTAL_ELEMENTS: dict[int, int] = {}


def _device_idx(device: torch.device) -> int:
    return device.index if device.index is not None else 0


def _get_telemetry_buf(device: torch.device) -> torch.Tensor:
    idx = _device_idx(device)
    buf = _TELEMETRY_BUFS.get(idx)
    if buf is None:
        buf = torch.zeros((4,), dtype=torch.int64, device=device)
        _TELEMETRY_BUFS[idx] = buf
        _TOTAL_ELEMENTS.setdefault(idx, 0)
    return buf


def _add_quant_elements(device: torch.device, n_elems: int) -> None:
    idx = _device_idx(device)
    _TOTAL_ELEMENTS[idx] = _TOTAL_ELEMENTS.get(idx, 0) + int(n_elems)


def get_nvfp4_telemetry(*, device: torch.device | None = None, reset: bool = False) -> dict[str, int | float]:
    """Read device saturation and nonfinite counters plus exact element-level code_sat_rate."""
    if device is None:
        if not _TELEMETRY_BUFS:
            return {
                "scale_sat": 0, "code_sat": 0, "total_elements": 0,
                "code_sat_rate": 0.0, "nonfinite": 0, "m_fp8_sat": 0,
            }
        totals = [0, 0, 0, 0]
        total_elems = 0
        for idx, buf in _TELEMETRY_BUFS.items():
            vals = buf.detach().cpu().tolist()
            for i in range(4):
                totals[i] += int(vals[i])
            total_elems += int(_TOTAL_ELEMENTS.get(idx, 0))
            if reset:
                buf.zero_()
                _TOTAL_ELEMENTS[idx] = 0
        return {
            "scale_sat": totals[0],
            "code_sat": totals[1],
            "total_elements": total_elems,
            "code_sat_rate": float(totals[1]) / float(max(total_elems, 1)),
            "nonfinite": totals[2],
            "m_fp8_sat": totals[3],
        }
    idx = _device_idx(device)
    buf = _get_telemetry_buf(device)
    vals = [int(v) for v in buf.detach().cpu().tolist()]
    total_elems = int(_TOTAL_ELEMENTS.get(idx, 0))
    if reset:
        buf.zero_()
        _TOTAL_ELEMENTS[idx] = 0
    return {
        "scale_sat": vals[0],
        "code_sat": vals[1],
        "total_elements": total_elems,
        "code_sat_rate": float(vals[1]) / float(max(total_elems, 1)),
        "nonfinite": vals[2],
        "m_fp8_sat": vals[3],
    }


def reset_nvfp4_telemetry() -> None:
    for idx, buf in _TELEMETRY_BUFS.items():
        buf.zero_()
        _TOTAL_ELEMENTS[idx] = 0


def load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _LOCK:
        if _EXT is not None:
            return _EXT
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("csrc") / "sm121_t2_nvfp4_grouped.cu"
        digest = sha256(source.read_bytes()).hexdigest()[:12]
        interpreter_bin = str(Path(sys.prefix) / "bin")
        if interpreter_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = os.pathsep.join((interpreter_bin, os.environ.get("PATH", "")))
        from .build_tools import ensure_ninja_on_path

        ensure_ninja_on_path()
        os.environ.setdefault("CXX", "/usr/bin/g++")
        _EXT = load(
            name=f"mesh_sm121_t2_nvfp4_grouped_{digest}",
            sources=[str(source)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=[
                "-O3",
                "-ccbin=/usr/bin/g++",
                "--generate-code=arch=compute_121a,code=sm_121a",
                "-lineinfo",
            ],
            verbose=os.environ.get("MESH_T2_NVFP4_VERBOSE", "0") == "1",
        )
    return _EXT


def pack_ternary_2bit_kmajor(w_i8: torch.Tensor) -> torch.Tensor:
    """Pack [E, N, K] int8 ternary {-1, 0, +1} -> [E, K//4, N] uint8 (0->0, +1->1, -1->2)."""
    E, N, K = w_i8.shape
    assert K % 4 == 0
    codes = torch.where(w_i8 > 0, 1, torch.where(w_i8 < 0, 2, 0)).to(torch.uint8)
    c4 = codes.view(E, N, K // 4, 4)
    packed = c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)
    return packed.transpose(1, 2).contiguous()


def build_group_map_nosync(counts: torch.Tensor, total_rows: int, block_m: int = 64):
    """Zero-host-sync group map for all E experts (binary search skips zero-count experts)."""
    E = int(counts.numel())
    counts_i64 = counts.to(torch.int64).contiguous()
    active = torch.arange(E, dtype=torch.int64, device=counts.device)
    offsets = (torch.cumsum(counts_i64, dim=0) - counts_i64).contiguous()
    tiles = (counts_i64 + (block_m - 1)) // block_m
    tile_ends = torch.cumsum(tiles, dim=0).contiguous()
    max_tiles = (int(total_rows) + block_m - 1) // block_m + E
    return active, offsets, counts_i64, tile_ends, max_tiles


def t2_nvfp4_grouped_wgrad_dc_db(
    h_saved: torch.Tensor | None,
    dp_q: torch.Tensor,
    dp_s: torch.Tensor,
    dzd: torch.Tensor,
    zu: torch.Tensor,
    group_map,
    dc_grad: torch.Tensor | None,
    db_grad: torch.Tensor | None,
    *,
    dp_tscale: float = 1.0,
    accum: bool | None = None,
    accum_dc: bool | None = None,
    accum_db: bool | None = None,
    m_saved_q: torch.Tensor | None = None,
    m_saved_s: torch.Tensor | None = None,
    tscale_pair: torch.Tensor | None = None,
):
    if accum_dc is None:
        accum_dc = bool(accum) if accum is not None else False
    if accum_db is None:
        accum_db = bool(accum) if accum is not None else False
    active, offsets, counts, _, _ = group_map
    load_extension().t2_nvfp4_grouped_wgrad_dc_db(
        h_saved.contiguous() if h_saved is not None else None,
        dp_q.contiguous(), dp_s.contiguous(),
        dzd.contiguous(), zu.contiguous(),
        active, offsets, counts, dc_grad, db_grad,
        float(dp_tscale), bool(accum_dc), bool(accum_db),
        m_saved_q.contiguous() if m_saved_q is not None else None,
        m_saved_s.contiguous() if m_saved_s is not None else None,
        tscale_pair.contiguous() if tscale_pair is not None else None,
    )


def build_group_map(counts: torch.Tensor, block_m: int = 64):
    """Build (active, offsets, counts_active, tile_ends, total_tiles) for active experts."""
    counts_i64 = counts.to(torch.int64)
    active = torch.nonzero(counts_i64 > 0, as_tuple=False).flatten()
    if active.numel() == 0:
        z = torch.empty((0,), dtype=torch.int64, device=counts.device)
        return z, z, z, z, 0
    cnt_a = counts_i64[active].contiguous()
    off_a = torch.cumsum(cnt_a, dim=0) - cnt_a
    tiles = (cnt_a + (block_m - 1)) // block_m
    tile_ends = torch.cumsum(tiles, dim=0).contiguous()
    total_tiles = int(tile_ends[-1].item())
    return active.contiguous(), off_a.contiguous(), cnt_a, tile_ends, total_tiles


def quantize_nvfp4_linear(
    x: torch.Tensor,
    *,
    sr: bool = False,
    seed: int = 0,
    tscale: float = 1.0,
    auto_tscale: bool = False,
    rows_tok: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
):
    """Returns (q, sf, tscale_pair) where tscale_pair is device float32 [2] = {tscale, 1/tscale}."""
    sbuf = stats if stats is not None else _get_telemetry_buf(x.device)
    if stats is None:
        n_rows = int(rows_tok.shape[0]) if rows_tok is not None else int(x.shape[0])
        _add_quant_elements(x.device, n_rows * int(x.shape[1]))
    return load_extension().quantize_nvfp4_linear(
        x.contiguous(), bool(sr), int(seed), float(tscale), bool(auto_tscale),
        rows_tok.contiguous() if rows_tok is not None else None,
        sbuf,
    )


def t2_nvfp4_grouped_gemm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    bank: torch.Tensor,
    transposed: bool,
    group_map,
    n: int,
    *,
    alpha: torch.Tensor | None = None,
    tscale_pair: torch.Tensor | None = None,
    scalar_alpha: float = 1.0,
    lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    lora_scale: float = 1.0,
    out: torch.Tensor | None = None,
    next_first: torch.Tensor | None = None,
    write_h: int | bool = 1,
    coord_atomic: bool = True,
    stats: torch.Tensor | None = None,
    out_tscale_pair: torch.Tensor | None = None,
):
    active, offsets, counts, tile_ends, total_tiles = group_map
    ext = load_extension()
    sbuf = stats if stats is not None else _get_telemetry_buf(xq.device)
    u = b = None
    if lora is not None:
        u, b = lora[0].contiguous(), lora[1].contiguous()
    write_h_mode = int(write_h) if not isinstance(write_h, bool) else (1 if write_h else 0)
    hq = hs = fa = coord_part = mq = ms = None
    if next_first is not None:
        rows = int(xq.shape[0])
        if stats is None:
            _add_quant_elements(xq.device, rows * int(n))
        R = int(next_first.shape[1])
        fa = next_first.contiguous()
        hq = torch.empty((rows, int(n) // 2), dtype=torch.uint8, device=xq.device)
        hs = torch.empty((rows, int(n) // 16), dtype=torch.uint8, device=xq.device)
        if coord_atomic:
            coord_part = torch.zeros((rows, R), dtype=torch.float32, device=xq.device)
        else:
            coord_part = torch.empty((int(n) // 256, rows, R), dtype=torch.float32, device=xq.device)
        if write_h_mode == 2:
            mq = torch.empty((rows, int(n)), dtype=torch.uint8, device=xq.device)
            ms = torch.empty((rows, int(n) // 16), dtype=torch.uint8, device=xq.device)
    y = ext.t2_nvfp4_grouped_gemm(
        xq.contiguous(), xs.contiguous(), bank.contiguous(), bool(transposed),
        active, offsets, counts, tile_ends, int(total_tiles), int(n),
        alpha.float().contiguous() if alpha is not None else None,
        tscale_pair.contiguous() if tscale_pair is not None else None,
        float(scalar_alpha),
        u, b, float(lora_scale),
        out, hq, hs, fa, coord_part, int(write_h_mode), mq, ms, bool(coord_atomic),
        sbuf, out_tscale_pair,
    )
    if next_first is None:
        return y
    zd = coord_part.to(torch.bfloat16) if coord_atomic else ext.t2_reduce_coords_r(coord_part)
    if write_h_mode == 2:
        return (mq, ms), hq, hs, zd
    return y, hq, hs, zd


def t2_nvfp4_dn_dgrad_join(
    dyq: torch.Tensor,
    dys: torch.Tensor,
    bank_dn: torch.Tensor,
    group_map,
    n: int,
    *,
    alpha: torch.Tensor | None = None,
    tscale_pair: torch.Tensor | None = None,
    scalar_alpha: float = 1.0,
    h_saved: torch.Tensor | None = None,
    m_saved_q: torch.Tensor | None = None,
    m_saved_s: torch.Tensor | None = None,
    dzd: torch.Tensor,
    dn_A: torch.Tensor,
    zu: torch.Tensor,
    up_B: torch.Tensor,
    dc_grad: torch.Tensor | None = None,
    db_grad: torch.Tensor | None = None,
    dp_tscale: float = 1.0,
    sr_seed: int = 0,
    with_wgrad: bool = False,
    coord_atomic: bool = True,
    stats: torch.Tensor | None = None,
    out_tscale_pair: torch.Tensor | None = None,
):
    active, offsets, counts, tile_ends, total_tiles = group_map
    sbuf = stats if stats is not None else _get_telemetry_buf(dyq.device)
    if stats is None:
        _add_quant_elements(dyq.device, int(dyq.shape[0]) * int(n))
    return load_extension().t2_nvfp4_dn_dgrad_join(
        dyq.contiguous(), dys.contiguous(), bank_dn.contiguous(),
        active, offsets, counts, tile_ends, int(total_tiles), int(n),
        alpha.float().contiguous() if alpha is not None else None,
        tscale_pair.contiguous() if tscale_pair is not None else None,
        float(scalar_alpha),
        h_saved.contiguous() if h_saved is not None else None,
        dzd.contiguous(), dn_A.contiguous(),
        zu.contiguous(), up_B.contiguous(), dc_grad, db_grad,
        float(dp_tscale), int(sr_seed), bool(with_wgrad),
        m_saved_q.contiguous() if m_saved_q is not None else None,
        m_saved_s.contiguous() if m_saved_s is not None else None,
        bool(coord_atomic),
        sbuf, out_tscale_pair,
    )
