"""Kernel #1 + Item 3 (`the guards lane` robust-statistics hooks) Python wrapper:
  - Fused multithreaded streaming CSRC decode + BLAKE2b CID check + deterministic non-FMA merge
  - Cohort robust statistics (per-offer L2 norm, median norm, norm-clip scales) at zero extra pass
  - Tiled coordinate-wise `trimmed_mean` and `coord_median` over sparse CSRC offers for `the guards lane`
  - Parallel HQ4 result tensor encoder (`encode_hq4_result_tensor_native`)
"""
from __future__ import annotations

import ctypes
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ._loader import OwnedBuf, load_lib, native_workers

_B2_CID_RE = re.compile(r"^b2:[0-9a-f]{64}$")
_TRUNK_ERR_CID_MISMATCH = -10
_TRUNK_ERR_BINDING = -11


def _parse_b2_cid(cid: str) -> tuple[bool, bytes | None]:
    """Parse an expected `b2:<64 lowercase hex>` content-id string strictly.

    Returns:
      - `(False, None)` when `cid` is empty (no CID check requested).
      - `(True, raw_32b)` when `cid` is well-formed `b2:` + 64 lowercase hex.
      - `(True, None)` when `cid` is non-empty but malformed -> caller MUST fail closed!
    """
    if not cid:
        return False, None
    s = str(cid)
    if not _B2_CID_RE.fullmatch(s):
        return True, None
    raw = bytes.fromhex(s[3:])
    if len(raw) != 32:
        return True, None
    return True, raw


def _validate_out_buffers(
    numel: int,
    acc_q_np: np.ndarray,
    acc_u_np: np.ndarray,
    acc_d_np: np.ndarray | None,
    support_np: np.ndarray,
) -> None:
    """M2: Validate caller-provided output arrays for dtype, size, contiguity, writability, and distinctness."""
    checks = [
        ("acc_q_np", acc_q_np, np.float32),
        ("acc_u_np", acc_u_np, np.float32),
        ("support_np", support_np, np.uint8),
    ]
    if acc_d_np is not None:
        checks.append(("acc_d_np", acc_d_np, np.float32))
    ranges: list[tuple[str, int, int]] = []
    for name, arr, want_dtype in checks:
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"{name} must be a numpy.ndarray")
        if arr.dtype != want_dtype:
            raise ValueError(f"{name} dtype must be {want_dtype}, got {arr.dtype}")
        if arr.ndim != 1 or arr.size != numel:
            raise ValueError(f"{name} must be 1-D with size {numel}, got shape {arr.shape}")
        if not arr.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        if not arr.flags.writeable:
            raise ValueError(f"{name} must be writeable")
        lo = int(arr.ctypes.data)
        hi = lo + int(arr.nbytes)
        ranges.append((name, lo, hi))
    if numel > 0:
        for i in range(len(ranges)):
            n1, a0, a1 = ranges[i]
            for j in range(i + 1, len(ranges)):
                n2, b0, b1 = ranges[j]
                if a0 < b1 and b0 < a1:
                    raise ValueError(f"output buffers {n1} and {n2} must be distinct (memory alias detected)")


def stream_merge_csrc_native(
    *,
    numel: int,
    block_size: int,
    value_bits: int,
    wire_lane: int,
    is_unit_domain: bool,
    key_offsets: Sequence[int],
    key_numels: Sequence[int],
    geometry_hash: int = 0,
    check_geometry_hash: bool = False,
    check_binding: bool = False,
    fragment_id: int = 0,
    version: int = 0,
    fresh_sem_hashes: Sequence[int] = (),
    debt_sem_hashes: Sequence[int] = (),
    fresh_blobs: Sequence[bytes],
    debt_blobs: Sequence[bytes],
    box_ids: Sequence[int],
    fresh_cids: Sequence[str] = (),
    debt_cids: Sequence[str] = (),
    weights: Sequence[float],
    g_norms: Sequence[float],
    any_debt: bool = True,
    norm_clip_mult: float = 0.0,
    norm_floor: float = 1e-12,
    workers: int = 0,
    acc_q_np: np.ndarray | None = None,
    acc_u_np: np.ndarray | None = None,
    acc_d_np: np.ndarray | None = None,
    support_np: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stream-decode and fold `K` raw CSRC offers directly into `(acc_q, acc_u, acc_d, support)`.

    Zero intermediate per-offer dense/float32 allocations; bit-for-bit identical IEEE-754
    non-FMA accumulation order to `mesh.runtime.trunk_syncer.merge.merge_class`.
    Also returns cohort robust norm stats (`sent_norms`, `debt_norms`, `median_norm`,
    `clip_scales`, `densities`) for `the guards lane` at zero extra cost.
    """
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")

    n_keys = len(key_offsets)
    k_offers = len(fresh_blobs)

    ko_arr = (ctypes.c_size_t * n_keys)(*[int(x) for x in key_offsets])
    kn_arr = (ctypes.c_size_t * n_keys)(*[int(x) for x in key_numels])
    fs_arr = (ctypes.c_uint64 * len(fresh_sem_hashes))(*[int(x) for x in fresh_sem_hashes]) if fresh_sem_hashes else None
    ds_arr = (ctypes.c_uint64 * len(debt_sem_hashes))(*[int(x) for x in debt_sem_hashes]) if debt_sem_hashes else None

    f_ptrs = (ctypes.c_void_p * k_offers)()
    f_lens = (ctypes.c_size_t * k_offers)()
    d_ptrs = (ctypes.c_void_p * k_offers)()
    d_lens = (ctypes.c_size_t * k_offers)()
    # Allocate or validate output NumPy buffers BEFORE any early return or FFI call (M2)
    if acc_q_np is None:
        acc_q_np = np.zeros(numel, dtype=np.float32)
    if acc_u_np is None:
        acc_u_np = np.zeros(numel, dtype=np.float32)
    if any_debt and acc_d_np is None:
        acc_d_np = np.zeros(numel, dtype=np.float32)
    if support_np is None:
        support_np = np.zeros(numel, dtype=np.uint8)
    _validate_out_buffers(numel, acc_q_np, acc_u_np, acc_d_np, support_np)

    def _fail_result(rc_code: int, offer_idx: int) -> dict[str, Any]:
        return {
            "rc": int(rc_code),
            "failed_offer_idx": int(offer_idx),
            "acc_q": torch.from_numpy(acc_q_np),
            "acc_u": torch.from_numpy(acc_u_np),
            "acc_d": torch.from_numpy(acc_d_np) if acc_d_np is not None else None,
            "support": torch.from_numpy(support_np.view(np.bool_)),
            "sent_norms": [0.0] * k_offers,
            "debt_norms": [0.0] * k_offers,
            "densities": [0.0] * k_offers,
            "clip_scales": [1.0] * k_offers,
            "median_norm": 0.0,
        }

    # L1: Preserve full unsigned integer identity width (never truncate 64-bit ids to 32-bit).
    frag_int = int(fragment_id)
    if check_binding and (frag_int < 0 or frag_int > 0xFFFFFFFFFFFFFFFF):
        return _fail_result(_TRUNK_ERR_BINDING, 0 if k_offers else -1)
    box_ints = [int(x) for x in box_ids]
    if check_binding:
        for idx_b, b_val in enumerate(box_ints):
            if b_val < 0 or b_val > 0xFFFFFFFFFFFFFFFF:
                return _fail_result(_TRUNK_ERR_BINDING, idx_b)
    b_ids = (ctypes.c_uint64 * k_offers)(*[x & 0xFFFFFFFFFFFFFFFF for x in box_ints])
    w_arr = (ctypes.c_double * k_offers)(*[float(x) for x in weights])
    gn_arr = (ctypes.c_double * k_offers)(*[float(x) for x in g_norms])

    keep: list[bytes] = []
    for i in range(k_offers):
        fb = fresh_blobs[i] if type(fresh_blobs[i]) is bytes else bytes(fresh_blobs[i])
        db = debt_blobs[i] if type(debt_blobs[i]) is bytes else bytes(debt_blobs[i])
        keep.extend((fb, db))
        f_ptrs[i] = ctypes.cast(ctypes.c_char_p(fb), ctypes.c_void_p).value if len(fb) else 0
        f_lens[i] = len(fb)
        d_ptrs[i] = ctypes.cast(ctypes.c_char_p(db), ctypes.c_void_p).value if len(db) else 0
        d_lens[i] = len(db)

    # D2 & M1: Strict CID check — any non-empty malformed CID MUST fail closed (never skip or resize buffer)
    fcids_buf = bytearray(k_offers * 32)
    fhas_arr = (ctypes.c_uint8 * k_offers)()
    for i, cstr in enumerate(fresh_cids):
        has_cid, raw_c = _parse_b2_cid(cstr)
        if has_cid:
            if raw_c is None:
                return _fail_result(_TRUNK_ERR_CID_MISMATCH, i)
            assert len(raw_c) == 32
            fcids_buf[i * 32 : (i + 1) * 32] = raw_c
            fhas_arr[i] = 1
    fcids_arr = (ctypes.c_uint8 * (k_offers * 32)).from_buffer(fcids_buf) if k_offers else None

    dcids_buf = bytearray(k_offers * 32)
    dhas_arr = (ctypes.c_uint8 * k_offers)()
    for i, cstr in enumerate(debt_cids):
        if d_lens[i] > 0:
            has_cid, raw_c = _parse_b2_cid(cstr)
            if has_cid:
                if raw_c is None:
                    return _fail_result(_TRUNK_ERR_CID_MISMATCH, i)
                assert len(raw_c) == 32
                dcids_buf[i * 32 : (i + 1) * 32] = raw_c
                dhas_arr[i] = 1
    dcids_arr = (ctypes.c_uint8 * (k_offers * 32)).from_buffer(dcids_buf) if k_offers else None

    out_sent = (ctypes.c_double * k_offers)()
    out_debt = (ctypes.c_double * k_offers)()
    out_dens = (ctypes.c_double * k_offers)()
    out_clips = (ctypes.c_double * k_offers)()
    out_med = ctypes.c_double(0.0)
    out_fail = ctypes.c_int32(-1)

    w_threads = workers if workers > 0 else native_workers(4)
    rc = lib.mesh_native_trunk_merge_stream(
        numel,
        block_size,
        int(value_bits),
        int(wire_lane),
        1 if is_unit_domain else 0,
        n_keys,
        ctypes.byref(ko_arr),
        ctypes.byref(kn_arr),
        int(geometry_hash),
        1 if check_geometry_hash else 0,
        1 if check_binding else 0,
        int(fragment_id),
        int(version),
        len(fresh_sem_hashes),
        ctypes.byref(fs_arr) if fs_arr is not None else 0,
        len(debt_sem_hashes),
        ctypes.byref(ds_arr) if ds_arr is not None else 0,
        k_offers,
        ctypes.byref(f_ptrs) if k_offers else 0,
        ctypes.byref(f_lens) if k_offers else 0,
        ctypes.byref(d_ptrs) if k_offers else 0,
        ctypes.byref(d_lens) if k_offers else 0,
        ctypes.byref(b_ids) if k_offers else 0,
        ctypes.byref(fcids_arr) if fcids_arr is not None else 0,
        ctypes.byref(fhas_arr) if k_offers else 0,
        ctypes.byref(dcids_arr) if dcids_arr is not None else 0,
        ctypes.byref(dhas_arr) if k_offers else 0,
        ctypes.byref(w_arr) if k_offers else 0,
        ctypes.byref(gn_arr) if k_offers else 0,
        float(norm_clip_mult),
        float(norm_floor),
        acc_q_np.ctypes.data,
        acc_u_np.ctypes.data,
        acc_d_np.ctypes.data if acc_d_np is not None else 0,
        support_np.ctypes.data,
        ctypes.byref(out_sent) if k_offers else 0,
        ctypes.byref(out_debt) if k_offers else 0,
        ctypes.byref(out_dens) if k_offers else 0,
        ctypes.byref(out_clips) if k_offers else 0,
        ctypes.byref(out_med),
        ctypes.byref(out_fail),
        w_threads,
    )
    return {
        "rc": int(rc),
        "failed_offer_idx": int(out_fail.value),
        "acc_q": torch.from_numpy(acc_q_np),
        "acc_u": torch.from_numpy(acc_u_np),
        "acc_d": torch.from_numpy(acc_d_np) if acc_d_np is not None else None,
        "support": torch.from_numpy(support_np.view(np.bool_)),
        "sent_norms": [float(out_sent[i]) for i in range(k_offers)],
        "debt_norms": [float(out_debt[i]) for i in range(k_offers)],
        "densities": [float(out_dens[i]) for i in range(k_offers)],
        "clip_scales": [float(out_clips[i]) for i in range(k_offers)],
        "median_norm": float(out_med.value),
    }


def robust_aggregate_sparse_csrc_native(
    *,
    numel: int,
    block_size: int,
    value_bits: int,
    wire_lane: int,
    key_offsets: Sequence[int],
    key_numels: Sequence[int],
    fresh_blobs: Sequence[bytes],
    offer_scales: Sequence[float] | None = None,
    mode: str = "trimmed_mean",
    trim_fraction: float = 0.20,
    tile_blocks: int = 1024,
    workers: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Item 3 `the guards lane` hook: exact tiled coordinate-wise `trimmed_mean` or `coord_median`
    over sparse CSRC offer blobs, with active-support scaling `(m_j / K)` matching
    `the guards lane:mesh/guards/robust_agg.py:_trimmed_tile_worker`.

    Returns `(agg_tensor_f32, support_bool, stats_dict)` where `stats_dict` includes
    `per_offer_norms` and `median_norm`.
    """
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")

    mode_code = 1 if mode == "trimmed_mean" else (2 if mode == "coord_median" else 0)
    if mode_code == 0:
        raise ValueError(f"unsupported robust mode {mode!r}; expected 'trimmed_mean' or 'coord_median'")

    n_keys = len(key_offsets)
    k_offers = len(fresh_blobs)
    ko_arr = (ctypes.c_size_t * n_keys)(*[int(x) for x in key_offsets])
    kn_arr = (ctypes.c_size_t * n_keys)(*[int(x) for x in key_numels])
    f_ptrs = (ctypes.c_void_p * k_offers)()
    f_lens = (ctypes.c_size_t * k_offers)()
    keep: list[bytes] = []
    for i in range(k_offers):
        fb = fresh_blobs[i] if type(fresh_blobs[i]) is bytes else bytes(fresh_blobs[i])
        keep.append(fb)
        f_ptrs[i] = ctypes.cast(ctypes.c_char_p(fb), ctypes.c_void_p).value if len(fb) else 0
        f_lens[i] = len(fb)
    scales = offer_scales if offer_scales is not None else [1.0] * k_offers
    sc_arr = (ctypes.c_float * k_offers)(*[float(x) for x in scales])

    out_vals_np = np.zeros(numel, dtype=np.float32)
    out_sup_np = np.zeros(numel, dtype=np.uint8)
    out_norms = (ctypes.c_double * k_offers)()
    w_threads = workers if workers > 0 else native_workers(4)

    rc = lib.mesh_native_trunk_robust_aggregate(
        numel,
        block_size,
        int(value_bits),
        int(wire_lane),
        n_keys,
        ctypes.byref(ko_arr),
        ctypes.byref(kn_arr),
        k_offers,
        ctypes.byref(f_ptrs),
        ctypes.byref(f_lens),
        ctypes.byref(sc_arr),
        mode_code,
        float(trim_fraction),
        int(tile_blocks),
        out_vals_np.ctypes.data,
        out_sup_np.ctypes.data,
        ctypes.byref(out_norms),
        w_threads,
    )
    if rc != 0:
        raise RuntimeError(f"mesh_native_trunk_robust_aggregate failed with rc={rc}")

    norms = [float(out_norms[i]) for i in range(k_offers)]
    pos = sorted(x for x in norms if math.isfinite(x) and x > 0.0)
    med = 0.0 if not pos else (pos[len(pos) // 2] if len(pos) % 2 else 0.5 * (pos[len(pos) // 2 - 1] + pos[len(pos) // 2]))
    return (
        torch.from_numpy(out_vals_np),
        torch.from_numpy(out_sup_np.view(np.bool_)),
        {
            "mode": mode,
            "trim_fraction": float(trim_fraction),
            "k_offers": k_offers,
            "per_offer_norms": norms,
            "median_norm": med,
        },
    )


def encode_hq4_result_tensor_native(
    values: np.ndarray,
    touched: np.ndarray,
    *,
    block_size: int,
    workers: int = 0,
) -> bytes:
    """Bit-for-bit drop-in for `csrda_wire._encode_result_tensor(..., dtype_code=RESULT_HQ4)`."""
    lib = load_lib()
    if lib is None:
        raise RuntimeError("libmesh_native is not loaded")

    flat_v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    flat_t = np.ascontiguousarray(touched, dtype=np.uint8).reshape(-1)
    if flat_v.size != flat_t.size:
        raise ValueError("result tensor size mismatch")
    out_buf_ptr = ctypes.POINTER(OwnedBuf)()
    w_threads = workers if workers > 0 else native_workers(4)

    rc = lib.mesh_native_encode_hq4_tensor(
        flat_v.ctypes.data,
        flat_t.ctypes.data,
        flat_v.size,
        int(block_size),
        w_threads,
        ctypes.byref(out_buf_ptr),
    )
    if rc != 0:
        raise ValueError(f"native HQ4 encode failed (rc={rc})")
    try:
        owned = out_buf_ptr.contents
        return ctypes.string_at(owned.ptr, owned.len) if owned.len else b""
    finally:
        lib.mesh_native_buf_free(out_buf_ptr)


def run_native_merge_loop(
    *,
    queue: Sequence[tuple[Any, Any, float, Any, Any]],
    view: Any,
    cls: str,
    fragment_id: int,
    produced: int,
    any_debt: bool,
    cfg: Any,
    radial: str,
    radial_raw: str,
    fresh_sem_hashes: Sequence[int],
    debt_sem_hashes: Sequence[int],
    workers: int,
    streaming_fetch: Any | None = None,
    chunk_size: int = 16,
) -> dict[str, Any] | None:
    """Drop-in replacement for the decode+fold loop inside `merge.merge_class`.

    Streams raw CSRC offer blobs directly through `mesh_native_trunk_merge_stream`
    in bounded chunks (both in-memory and streaming `_StreamingPacketStore` modes!),
    returning the exact accumulators, telemetry rows, and `the guards lane` cohort norm
    statistics. Returns None on any fetch/binding/wire error so `merge_class` falls
    back cleanly to the exact pure-Python error handling.
    """
    if not queue or view is None:
        return None

    numel = int(view.numel)
    acc_q_np = np.zeros(numel, dtype=np.float32)
    acc_u_np = np.zeros(numel, dtype=np.float32)
    acc_d_np = np.zeros(numel, dtype=np.float32) if any_debt else None
    support_np = np.zeros(numel, dtype=np.uint8)

    n_total = len(queue)
    step = max(1, int(chunk_size)) if streaming_fetch is not None else n_total
    sent_norms: list[float] = []
    debt_norms: list[float] = []
    densities: list[float] = []

    key_offsets = [int(o) for o in view.offsets]
    key_numels = [int(n) for n in view.numels]
    geom_hash = int(view.geometry_hash())
    f_sem = tuple(int(h) for h in fresh_sem_hashes)
    d_sem = tuple(int(h) for h in debt_sem_hashes)

    for off in range(0, n_total, step):
        sub = queue[off : off + step]
        fresh_blobs: list[bytes] = []
        debt_blobs: list[bytes] = []
        if streaming_fetch is not None:
            try:
                for env, _lane, _w, _fb, has_debt_flag in sub:
                    fb, db = streaming_fetch(env.offer_id, cls)
                    fresh_blobs.append(bytes(fb))
                    debt_blobs.append(bytes(db) if (has_debt_flag and db) else b"")
            except Exception:
                return None
        else:
            for item in sub:
                fresh_blobs.append(bytes(item[3]))
                debt_blobs.append(bytes(item[4]) if item[4] else b"")

        box_ids = [int(item[0].node_id) for item in sub]
        fresh_cids = [str(item[1].fresh_cid) for item in sub]
        debt_cids = [str(item[1].debt_cid) if debt_blobs[j] else "" for j, item in enumerate(sub)]
        weights = [float(item[2]) for item in sub]
        g_norms = [float(item[1].g_norm) for item in sub]

        res = stream_merge_csrc_native(
            numel=numel,
            block_size=int(view.block_size),
            value_bits=int(view.value_bits),
            wire_lane=int(view.wire_lane),
            is_unit_domain=bool(view.is_unit_domain),
            key_offsets=key_offsets,
            key_numels=key_numels,
            geometry_hash=geom_hash,
            check_geometry_hash=True,
            check_binding=True,
            fragment_id=int(fragment_id),
            version=int(produced),
            fresh_sem_hashes=f_sem,
            debt_sem_hashes=d_sem,
            fresh_blobs=fresh_blobs,
            debt_blobs=debt_blobs,
            box_ids=box_ids,
            fresh_cids=fresh_cids,
            debt_cids=debt_cids,
            weights=weights,
            g_norms=g_norms,
            any_debt=any_debt,
            workers=max(1, int(workers)),
            acc_q_np=acc_q_np,
            acc_u_np=acc_u_np,
            acc_d_np=acc_d_np,
            support_np=support_np,
        )
        if res["rc"] != 0:
            return None
        sent_norms.extend(res["sent_norms"])
        debt_norms.extend(res["debt_norms"])
        densities.extend(res["densities"])

    pos_norms = sorted(x for x in sent_norms if math.isfinite(x) and x > 0.0)
    median_norm = (
        0.0
        if not pos_norms
        else (pos_norms[len(pos_norms) // 2] if len(pos_norms) % 2 else 0.5 * (pos_norms[len(pos_norms) // 2 - 1] + pos_norms[len(pos_norms) // 2]))
    )

    rows: list[dict[str, Any]] = []
    n_used: dict[str, float] = {}
    dens_w: dict[float, float] = {}
    sum_w_all = 0.0
    sum_w_nz = 0.0
    sum_wn = 0.0
    sum_we = 0.0
    sum_wg = 0.0
    n_admitted = 0
    n_nonzero = 0

    for i, (env, lane, w, _fb, _db) in enumerate(queue):
        n_admitted += 1
        sum_w_all += w
        g_norm = float(lane.g_norm)
        e_norm = float(lane.e_norm)
        if g_norm > 0.0:
            sum_we += w * e_norm
            sum_wg += w * g_norm
        sent = sent_norms[i]
        row: dict[str, Any] = {
            "offer_id": env.offer_id,
            "node_id": int(env.node_id),
            "incarnation": int(env.incarnation),
            "weight": w,
            "g_norm": g_norm,
            "e_norm": e_norm,
            "sent_norm": sent,
            "c_tokens": int(env.c_tokens),
            "c_steps": int(env.c_steps),
        }
        if not (sent > 0.0) or not math.isfinite(sent):
            n_used[env.offer_id] = 0.0
            row["n_used"] = 0.0
            row["dropped"] = "zero_packet" if sent == 0.0 else "nonfinite"
            rows.append(row)
            continue
        n_i = g_norm if radial == radial_raw else sent
        if math.isfinite(cfg.rms_clip):
            n_i = min(n_i, float(cfg.rms_clip) * math.sqrt(float(view.class_numel)))
        n_used[env.offer_id] = float(n_i)
        row["n_used"] = float(n_i)
        rows.append(row)
        n_nonzero += 1
        sum_w_nz += w
        sum_wn += w * n_i
        d_val = float(densities[i])
        dens_w[d_val] = dens_w.get(d_val, 0.0) + w

    return {
        "acc_q": torch.from_numpy(acc_q_np),
        "acc_u": torch.from_numpy(acc_u_np),
        "acc_d": torch.from_numpy(acc_d_np) if acc_d_np is not None else None,
        "support": torch.from_numpy(support_np.view(np.bool_)),
        "rows": rows,
        "n_used": n_used,
        "dens_w": dens_w,
        "sum_w_all": sum_w_all,
        "sum_w_nz": sum_w_nz,
        "sum_wn": sum_wn,
        "sum_we": sum_we,
        "sum_wg": sum_wg,
        "n_admitted": n_admitted,
        "n_nonzero": n_nonzero,
        "median_norm": median_norm,
        "sent_norms": sent_norms,
        "debt_norms": debt_norms,
    }

