"""One hidden stream for MXFP8/coordinates and both rank-sized wgrads.

Each (active expert, K split) owns its wgrad columns, looping over column
blocks outside pipelined row chunks. No floating-point atomics or cross-program
wgrad reductions are used. Coordinate partials accumulate column blocks in a
fixed order in FP32 scratch [splits, rows, 2, padded R], then reduce over splits.
Only the first column block initializes scratch; later blocks read/modify/write
it. Each program revisits only its expert's rows, allowing L2 cache reuse.
Scale padding is zero; only populated scale bytes have a reference contract
(the original quantizer leaves unused padding uninitialized).
"""
from __future__ import annotations

import os
import torch
from mesh.model.fused_coordquant import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl
    from triton.runtime.errors import OutOfResources

    @triton.jit
    def _hidden_kernel(DH, H, U, V, FL, FA, CS, Q, S, P, GB, GA,
                       ACTIVE, OFFSETS, COUNTS,
                       K: tl.constexpr, R: tl.constexpr, BR: tl.constexpr,
                       ROWS: tl.constexpr, BM: tl.constexpr, BKC: tl.constexpr,
                       BLOCKS_PER_SPLIT: tl.constexpr, STAGES: tl.constexpr,
                       COL_TILES: tl.constexpr, SEGMENT_BYTES: tl.constexpr,
                       RAGGED: tl.constexpr, COL_SCALES: tl.constexpr):
        ai = tl.program_id(0)
        split = tl.program_id(1)
        count = tl.load(COUNTS + ai)
        # Empty experts retain their zero-filled wgrads and load no factors.
        if count > 0:
            e = tl.load(ACTIVE + ai).to(tl.int64)
            offset = tl.load(OFFSETS + ai).to(tl.int64)
            for kb in range(BLOCKS_PER_SPLIT):
                cb = split * BLOCKS_PER_SPLIT + kb
                cols = cb * BKC + tl.arange(0, BKC)
                rr = tl.arange(0, BR)
                # One N=2*BR coordinate MMA and one contiguous scratch row.
                # Each output lane retains the same K reduction as before.
                pair_rr = tl.arange(0, 2 * BR)
                factor_ptr = tl.where(pair_rr[None, :] < BR, FL, FA)
                factors = tl.load(factor_ptr + e * K * R + cols[:, None] * R
                                  + (pair_rr % BR)[None, :],
                                  (cols[:, None] < K) & ((pair_rr % BR)[None, :] < R), 0)
                cs = tl.load(CS + e * K + cols, cols < K, 0) if COL_SCALES else tl.full((BKC,), 1, tl.float32)
                gb = tl.zeros((BKC, BR), tl.float32)
                ga = tl.zeros((BKC, BR), tl.float32)
                for start in tl.range(0, count, BM, num_stages=STAGES):
                    local = start + tl.arange(0, BM)
                    rows = offset + local.to(tl.int64)
                    # Produce [K,M] directly for both wgrad left operands.
                    mask = (cols[:, None] < K) & (local[None, :] < count)
                    dh = tl.load(DH + cols[:, None] + rows[None, :] * K, mask, 0).to(tl.float32)
                    hp = tl.load(H + cols[:, None] + rows[None, :] * K, mask, 0).to(tl.float32)
                    positive = tl.maximum(hp, 0.0)
                    g = (dh * (2.0 * positive)).to(tl.bfloat16)
                    h2 = (positive * positive).to(tl.bfloat16)
                    u = tl.load(U + rows[:, None] * R + rr[None, :],
                                (local[:, None] < count) & (rr[None, :] < R), 0)
                    v = tl.load(V + rows[:, None] * R + rr[None, :],
                                (local[:, None] < count) & (rr[None, :] < R), 0)
                    # Match grouped_wgrad's separately rounded dot then FP32 add.
                    gb += tl.dot(g, u, out_dtype=tl.float32)
                    ga += tl.dot(h2, v, out_dtype=tl.float32)
                    pair = tl.dot(tl.trans(g), factors, out_dtype=tl.float32)
                    pp = P + ((split.to(tl.int64) * ROWS + rows[:, None]) * 2 * BR + pair_rr[None, :])
                    # First kb initializes without reading uninitialized scratch.
                    # Every later kb adds a separately rounded FP32 dot in order.
                    if kb != 0:
                        pair = tl.load(pp, local[:, None] < count, 0) + pair
                    tl.store(pp, pair, local[:, None] < count)
                    # Keep quantization in g's [K,M] orientation: no separate
                    # row-major FP32 tile. Scales and factors are hoisted per kb.
                    values = tl.reshape(g, (BKC // 32, 32, BM)).to(tl.float32)
                    values = values * tl.reshape(cs, (BKC // 32, 32, 1))
                    amax = tl.maximum(tl.max(tl.abs(values), 1), 1e-12)
                    exponent = tl.ceil(tl.log2(amax / 448.0))
                    exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
                    encoded = (values / tl.exp2(exponent)[:, None, :]).to(tl.float8e4nv)
                    tl.store(Q + cols[:, None] + rows[None, :] * K,
                             tl.reshape(encoded, (BKC, BM)).to(tl.uint8, bitcast=True), mask)
                    kg = cb * (BKC // 32) + tl.arange(0, BKC // 32)
                    outer = local % 128
                    row_swz = (outer % 32) * 16 + (outer // 32) * 4
                    swz = 512 * ((local // 128)[:, None] * COL_TILES + (kg // 4)[None, :]) + row_swz[:, None] + (kg % 4)[None, :]
                    base = ((offset + 127) // 128 + ai) * COL_TILES * 512 if RAGGED else ai.to(tl.int64) * SEGMENT_BYTES
                    tl.store(S + base + swz, tl.trans(exponent + 127.0).to(tl.uint8),
                             (local[:, None] < count) & (kg[None, :] < K // 32))
                tl.store(GB + e * K * R + cols[:, None] * R + rr[None, :], gb.to(tl.bfloat16),
                         (cols[:, None] < K) & (rr[None, :] < R))
                tl.store(GA + e * R * K + rr[None, :] * K + cols[:, None], ga.to(tl.bfloat16),
                         (rr[None, :] < R) & (cols[:, None] < K))

    @triton.jit
    def _reduce_coords(P, L, A, ROWS: tl.constexpr, R: tl.constexpr,
                       BR: tl.constexpr, BLOCKS: tl.constexpr, BM: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rr = tl.arange(0, 2 * BR)
        pair = tl.zeros((BM, 2 * BR), tl.float32)
        for cb in range(BLOCKS):
            pp = P + ((tl.full((), cb, tl.int64) * ROWS + rows[:, None]) * 2 * BR + rr[None, :])
            pair += tl.load(pp, rows[:, None] < ROWS, 0)
        live, anchor = tl.split(tl.permute(tl.reshape(pair, (BM, 2, BR)), (0, 2, 1)))
        rank_lanes = tl.arange(0, BR)
        mask = (rows[:, None] < ROWS) & (rank_lanes[None, :] < R)
        tl.store(L + rows[:, None] * R + rank_lanes[None, :], live.to(tl.bfloat16), mask)
        tl.store(A + rows[:, None] * R + rank_lanes[None, :], anchor.to(tl.bfloat16), mask)


def _hidden_config(k, bm):
    """Resolve launch knobs, adapting default splits for narrow hidden widths."""
    # Production shape: SPLITS=8 / BM=64 / eight warps measured 1,179 us
    # versus 1,943 us for the three original passes (1.65x).
    loop_bm = int(os.environ.get("MESH_FUSED_BWD_HIDDEN_BM", "64"))
    bkc = int(os.environ.get("MESH_FUSED_BWD_HIDDEN_BKC", "128"))
    warps = int(os.environ.get("MESH_FUSED_BWD_HIDDEN_WARPS", "8"))
    stages = int(os.environ.get("MESH_FUSED_BWD_HIDDEN_STAGES", "2"))
    if (bm not in (64, 128) or loop_bm not in (32, 64, 128)
            or bkc not in (128, 256) or warps not in (4, 8) or stages not in (2, 3)):
        raise ValueError("fused backward requires map BM=64/128, loop BM=32/64/128, BKC=128/256, warps=4/8, stages=2/3")
    # Preserve K=128 support even when the requested tile is BKC=256.
    bkc = min(bkc, k)
    # Bound the staged BF16 hidden tile before launching. Even this lower
    # bound exceeds sm_120 capacity for BM=128/BKC=256, regardless of rank.
    staged_bytes = loop_bm * bkc * 2 * stages
    if staged_bytes > 101_376:
        raise ValueError(
            f"fused backward BM={loop_bm}, BKC={bkc}, stages={stages} "
            f"requires at least {staged_bytes:,} bytes shared memory; "
            "sm_120 limit is 101,376 bytes")
    requested = os.environ.get("MESH_FUSED_BWD_HIDDEN_SPLITS")
    if requested is None:
        # Largest split <= 8 that divides the K blocks (kappa: K=2304 -> 18 blocks -> 6 splits).
        splits = next((s for s in (8, 6, 4, 3, 2, 1) if k % (s * bkc) == 0), 1)
    else:
        splits = int(requested)
    if splits <= 0 or k % (splits * bkc):
        raise ValueError("fused backward requires positive SPLITS with K/SPLITS divisible by BKC")
    return loop_bm, bkc, splits, warps, stages


def fused_bwd_hidden(dh, up_pre, u_up, v_dn, first_live, first_anchor,
                     column_scales, direct_map, total_tiles, *, bm,
                     max_rows_per_group, ragged_scales):
    """Fuse compact ReLU2 backward consumers; factors are BF16 [E,K,R].

    The direct map must cover every compact row exactly once, with unique
    active expert ids and counts bounded by max_rows_per_group. BM describes
    the shared map; the row-loop BM knob may differ since tile_ends is unused.
    """
    if not HAS_TRITON or not dh.is_cuda:
        raise RuntimeError("fused_bwd_hidden requires Triton CUDA")
    rows, k = dh.shape
    experts, fk, rank = first_live.shape
    if k % 128 or fk != k or not 1 <= rank <= 32 or max_rows_per_group % 128:
        raise ValueError("requires K divisible by 128, rank in [1,32], 128-aligned capacity")
    loop_bm, bkc, splits, warps, stages = _hidden_config(k, bm)
    tensors = (dh, up_pre, u_up, v_dn, first_live, first_anchor)
    shapes = ((rows, k), (rows, k), (rows, rank), (rows, rank), (experts, k, rank), (experts, k, rank))
    for t, shape in zip(tensors, shapes):
        if t.shape != shape or t.dtype != torch.bfloat16 or t.device != dh.device:
            raise ValueError("hidden inputs/factors must be matching BF16 CUDA tensors")
    dh, up_pre, u_up, v_dn, first_live, first_anchor = (t.contiguous() for t in tensors)
    if column_scales is not None:
        if column_scales.shape != (experts, k) or column_scales.dtype != torch.float32 or column_scales.device != dh.device:
            raise ValueError("column_scales must be FP32 [E,K] on the input device")
        column_scales = column_scales.contiguous()
    active, offsets, counts, _ = direct_map
    groups = active.numel()
    col_tiles = k // 128
    segment = (max_rows_per_group // 128) * col_tiles * 512
    scale_bytes = ((triton.cdiv(rows, 128) + groups) * col_tiles * 512 if ragged_scales else groups * segment)
    q = torch.empty((rows, k), dtype=torch.uint8, device=dh.device)
    s = torch.zeros(scale_bytes, dtype=torch.uint8, device=dh.device)
    live = torch.empty((rows, rank), dtype=torch.bfloat16, device=dh.device)
    anchor = torch.empty_like(live)
    gb = torch.zeros((experts, k, rank), dtype=torch.bfloat16, device=dh.device)
    ga = torch.zeros((experts, rank, k), dtype=torch.bfloat16, device=dh.device)
    if rows and groups:
        br = max(16, triton.next_power_of_2(rank))
        partial = torch.empty((splits, rows, 2, br), dtype=torch.float32, device=dh.device)
        try:
            _hidden_kernel[(groups, splits)](
                dh, up_pre, u_up, v_dn, first_live, first_anchor,
                column_scales if column_scales is not None else dh,
                q, s, partial, gb, ga, active, offsets, counts,
                K=k, R=rank, BR=br, ROWS=rows, BM=loop_bm, BKC=bkc,
                BLOCKS_PER_SPLIT=k // (splits * bkc), STAGES=stages,
                COL_TILES=col_tiles, SEGMENT_BYTES=segment,
                RAGGED=bool(ragged_scales), COL_SCALES=column_scales is not None,
                num_warps=warps, num_stages=stages)
        except OutOfResources as exc:
            raise ValueError(f"fused backward launch exceeds GPU resources: {exc}") from exc
        _reduce_coords[(triton.cdiv(rows, 64),)](partial, live, anchor,
            ROWS=rows, R=rank, BR=br, BLOCKS=splits, BM=64,
            num_warps=4, num_stages=1)
    return q, s, live, anchor, gb, ga


_FALLBACK_REASONS = set()
_CALLS = 0


def _log_fallback(reason):
    if reason not in _FALLBACK_REASONS:
        _FALLBACK_REASONS.add(reason)
        print(f"[fused-bwd-hidden] fallback: {reason}; using default backward path", flush=True)


def prepare_fused_bwd_hidden(state, dh, up_pre, h, u_up, v_dn,
                             first_live, first_anchor, tile_map, *,
                             column_scales, up_relu2_grad_gate,
                             has_gate, fuse_derivative, backward_inplace,
                             hidden_is_relu2_source, max_rows_per_group):
    """Return fused results only when the exact up-transpose path accepts them.

    Unsupported env knobs and resource exhaustion return None, selecting the
    default coord/quant and wgrad consumers. Log each rejection reason once.
    """
    from mesh.model.moe_offload import (_unpack_tile_map,
        _use_cutlass_grouped_experts, _sparse_fp4_wanted)
    from mesh.model.federated_relora import _cutlass_lora_epilogue
    from mesh.model.fused_coordquant import fused_coord_quant_enabled, _fused_tile_config
    from mesh.model.triton_ternary_native import grouped_tile_config
    from mesh.model.cutlass_grouped_expert import _safe_group_row_capacity

    runtime = getattr(state, "federated_relora", None)
    reason = None
    if has_gate or not fuse_derivative or backward_inplace:
        reason = "requires ReLU2 derivative fusion without in-place backward"
    elif up_relu2_grad_gate is not up_pre:
        reason = "ReLU2 derivative gate must alias up_pre"
    elif not hidden_is_relu2_source or h is not up_pre:
        reason = "hidden must alias the ReLU2 source"
    elif runtime is not None and runtime.canonical_carry_enabled:
        reason = "canonical carry is active"
    elif runtime is not None and getattr(runtime, "owner_full_enabled", False) and not getattr(runtime, "owner_full_step_disabled", False) and runtime.owner_local_ids:
        reason = "owner full wgrads are active"
    elif runtime is not None and getattr(runtime, "ga_enabled", False) and getattr(runtime, "ga_slots", 0):
        reason = "GA sampling is active"
    elif not _use_cutlass_grouped_experts(state, state.all_lids) or not _cutlass_lora_epilogue() or not fused_coord_quant_enabled() or _sparse_fp4_wanted():
        reason = "requires CUTLASS grouped, LoRA epilogue and fused coord/quant"
    elif os.environ.get("MESH_CUTLASS_AUTO_GROW_ROWS", "0") == "1":
        reason = "automatic scale capacity growth is active"
    _, _, _, total_tiles, direct_map = _unpack_tile_map(tile_map)
    bm = grouped_tile_config()[0]
    configured_bm = 0
    if reason is None:
        try:
            configured_bm, _, _ = _fused_tile_config()
            _hidden_config(dh.shape[1], bm)
        except ValueError as exc:
            reason = str(exc)
    if reason is None and (direct_map is None or not total_tiles):
        reason = "requires nonempty compact direct map"
    if reason is None and (bm not in (64, 128) or configured_bm not in (0, bm)):
        reason = "unsupported shared coord/quant BM"
    if reason is None and (dh.shape[1] % 128 or not 1 <= first_live.shape[2] <= 32):
        reason = "unsupported hidden width or adapter rank"
    if reason is None and (not HAS_TRITON or not dh.is_cuda):
        reason = "Triton CUDA is unavailable"
    if reason is None and any(t.dtype != torch.bfloat16 for t in (dh, up_pre, u_up, v_dn, first_live, first_anchor)):
        reason = "requires BF16 operands"
    if reason is None and column_scales is not None and (
            column_scales.shape != first_live.shape[:2]
            or column_scales.dtype != torch.float32
            or column_scales.device != dh.device):
        reason = "column_scales must be FP32 [E,K] on the input device"
    if reason is not None:
        _log_fallback(reason)
        return None
    capacity = _safe_group_row_capacity(int(max_rows_per_group),
        int(os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")))
    try:
        result = fused_bwd_hidden(dh, up_pre, u_up, v_dn, first_live, first_anchor,
            column_scales, direct_map, total_tiles, bm=bm,
            max_rows_per_group=capacity,
            ragged_scales=os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1")
    except ValueError as exc:
        _log_fallback(str(exc))
        return None
    global _CALLS
    _CALLS += 1
    return result
