"""Sparse NVFP4 (2:4) expert execution — cuSPARSELt wrapper.

Gated by ``MESH_SPARSE_FP4=1``. The routed-expert ternary bases are frozen
between folds and 2:4-enforced at the runtime quantizer, so each base
compresses ONCE per fold (lossless — ternary is exact in E2M1) and every
forward runs the compressed operand at the measured 1.29-1.38x over the
dense-FP4 path.

Numerics contract: activations quantize to NVFP4 (E2M1 + vec32 ue4m3
scales) instead of the dense path's mxfp8. The expert alpha rides the
per-GEMM fp32 alpha, never a quantized scale. The A/B arms (t24k8/t24k11)
validated the 2:4 weight constraint; the fp4-activation delta is what the
shadow arm measures before any prod enablement.

Build inputs: MESH_CUSPARSELT_DIR must point at the cuSPARSELt >=0.8.1
redist archive root (include/ + lib/). 0.7.x refuses fp4 alg selection.
"""
from __future__ import annotations

import functools
import os

import torch

_EXT = None


def sparse_fp4_enabled() -> bool:
    return os.environ.get("MESH_SPARSE_FP4", "0") == "1"


@functools.lru_cache(maxsize=1)
def _cusparselt_dir() -> str:
    """Header/runtime consistency is LOAD-BEARING: torch's pip
    nvidia-cusparselt is already loaded in-process under the same SONAME,
    so whatever we compile against, THAT library serves the calls. Even a
    patch-version header skew (0.8.1.1 headers vs 0.8.1 runtime) corrupts
    the opaque alg-selection structs (observed glibc invalid-free in the
    tuner). Default to the pip package the process actually binds."""
    default = ""
    try:
        import nvidia  # type: ignore

        # nvidia is a NAMESPACE package: __file__ is None; walk __path__.
        for base in list(getattr(nvidia, "__path__", [])):
            cand = os.path.join(base, "cusparselt")
            if os.path.isdir(os.path.join(cand, "include")):
                default = cand
                break
    except Exception:  # noqa: BLE001
        pass
    d = os.environ.get("MESH_CUSPARSELT_DIR", "") or default
    if not d or not os.path.isdir(os.path.join(d, "include")):
        raise RuntimeError(
            f"cuSPARSELt dir {d!r} has no include/ — need the pip "
            "nvidia-cusparselt package or a redist archive matching the "
            "loaded runtime"
        )
    return d


def _load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    import fcntl
    import sys
    from torch.utils import cpp_extension

    # torch.cpp_extension looks up `ninja` on PATH, not the venv that
    # launched us. Trainer wrappers invoke torchrun by absolute path, so
    # venv/bin is often missing from PATH (ae20: ninja required).
    venv_bin = os.path.dirname(os.path.abspath(sys.executable))
    if venv_bin and venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")

    root = _cusparselt_dir()
    src = os.path.join(os.path.dirname(__file__), "csrc",
                       "sparse_fp4_expert.cu")
    # 8 ranks racing cpp_extension.load into one cache dir leave a ninja
    # file and no .so (ae20 box-n ImportError). Exclusive lock so one
    # compile finishes before anyone imports.
    lock_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "torch_extensions"
    )
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = os.path.join(lock_dir, "mesh_sparse_fp4_expert.lock")
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        if _EXT is not None:
            return _EXT
        _EXT = cpp_extension.load(
            name="mesh_sparse_fp4_expert",
            sources=[src],
            extra_include_paths=[os.path.join(root, "include")],
            extra_ldflags=[
                f"-L{os.path.join(root, 'lib')}",
                "-lcusparseLt",
                f"-Wl,-rpath,{os.path.join(root, 'lib')}",
            ],
            extra_cuda_cflags=["-O3"],
            verbose=os.environ.get("MESH_SPARSE_FP4_BUILD_VERBOSE", "0") == "1",
        )
    return _EXT


def preload_sparse_fp4_extension() -> bool:
    """Build/load ahead of the trainer (the prebuild entrypoint)."""
    _load_extension()
    return True


def prewarm_sparse_fp4_shapes(pairs: list[tuple[int, int]]) -> None:
    """Tune every m-bucket plan before any CUDA-graph / dynamo capture.

    The first production forward used to call ``sparse_fp4_prewarm`` lazily
    inside ``forward_hidden`` (ae21: illegal memory access / SIGABRT while
    torch dynamo was compiling the microbatch).
    """
    ext = _load_extension()
    buckets = list(range(16, 513, 16)) + list(range(768, 8193, 256))
    for n_out, k in pairs:
        n_out_i, k_i = int(n_out), int(k)
        if k_i % 128 or n_out_i < 1:
            continue
        key = (n_out_i, k_i)
        if key in _PREWARMED:
            continue
        ext.sparse_fp4_prewarm(n_out_i, k_i, buckets)
        _PREWARMED.add(key)
    if torch.cuda.is_available() and any(
        int(k) % 128 == 0 for _, k in pairs
    ):
        torch.cuda.synchronize()


class SparseExpertWeights:
    """Per-fold compressed 2:4 weights for one expert stack.

    ``codes`` is the [n_experts, n_out, k] int8 ternary stack the runtime
    quantizer already produces (2:4-legal by construction under
    MESH_TERNARY_24=1). Compression runs once; forwards reuse the blobs
    until the masters move (the caller keys cache validity exactly like
    _get_cached_ternary_stacks does, on parameter version counters).
    """

    def __init__(self, codes: torch.Tensor, alphas: torch.Tensor) -> None:
        ext = _load_extension()
        n_experts, n_out, k = codes.shape
        self.n_out = int(n_out)
        self.k = int(k)
        self.row_alphas = alphas if alphas.ndim == 2 else None
        self.alphas = [1.] * n_experts if self.row_alphas is not None else alphas.detach().float().cpu().tolist()
        self.compressed = [
            ext.sparse_compress_ternary(codes[e].contiguous())
            for e in range(n_experts)
        ]
        # Weight-side vec32 scales are identity (alpha rides the GEMM
        # alpha); one shared buffer serves every expert. Uniform values are
        # invariant under the swizzled tile layout, so a flat padded fill
        # is exact.
        c_pad = -(-(self.k // 32) // 4) * 4
        n_pad = -(-self.n_out // 128) * 128
        self._unit_scales = torch.full(
            (n_pad * c_pad,), 0x38, dtype=torch.uint8, device=codes.device,
        )
        self._c_pad = c_pad

    def forward(
        self,
        x: torch.Tensor,
        offsets: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Grouped forward over the expert-sorted padded row layout.

        ``x`` rows for expert e live at [offsets[e], offsets[e]+counts[e]).
        Rows are padded python-side to 256 multiples (zero rows) before the
        call so the plan cache stays bounded; see sparse_fp4_grouped_linear.
        """
        ext = _load_extension()
        xq, xs = ext.nvfp4_quantize(x)  # xs: FLAT swizzled scale bytes
        y = torch.zeros(
            (x.shape[0], self.n_out), dtype=torch.bfloat16, device=x.device
        )
        off = offsets.cpu().tolist()
        cnt = counts.cpu().tolist()
        cp = self._c_pad
        for e, (o, c) in enumerate(zip(off, cnt)):
            if c <= 0:
                continue
            # Row ranges are 128-aligned by the padding contract, so the
            # swizzled scale slice is the contiguous byte range
            # [o*c_pad, (o+c)*c_pad).
            if o % 128 or c % 128:
                raise ValueError(
                    "sparse-fp4 grouped rows must be 128-aligned "
                    f"(offset={o} count={c})"
                )
            y_t = ext.sparse_fp4_matmul(
                self.compressed[e],
                self._unit_scales,
                xq[o : o + c],
                xs[o * cp : (o + c) * cp],
                self.n_out,
                self.k,
                float(self.alphas[e]),
            )
            y[o : o + c] = y_t.t()
        if self.row_alphas is not None:
            from mesh.model.row_scales import scale_grouped_input
            if self.row_alphas.shape[1] != y.shape[1]:
                raise ValueError("row scales must match the logical output width (padded physical N)")
            y = scale_grouped_input(y, self.row_alphas, offsets, counts)
        return y


def pad_counts_256(counts: torch.Tensor) -> torch.Tensor:
    """Bucket token counts to 256 multiples (bounds the C++ plan cache)."""
    return ((counts + 255) // 256) * 256


# Side caches keyed by tensor identity (weakref-verified: data_ptr alone
# can collide when the allocator recycles a freed stack's memory). The
# grouped ternary cache rebuilds its stacks on every fold, so a new tensor
# object == new codes.
import weakref

_COMPRESSED_CACHE: dict = {}
_COMPRESSED_CACHE_MAX = 12


def compress_e2m1_stack(packed_stack: torch.Tensor, k: int) -> list:
    """Compress each expert's E2M1 ``[n_out, k/2]`` row, no identity cache.

    Offload staged scratch reuses one buffer across projections; caching by
    ``data_ptr`` would serve the wrong weights. Callers with a stable stack
    (moe_grouped) keep using ``_compressed_for_stack``.
    """
    if packed_stack.dim() != 3 or packed_stack.dtype != torch.uint8:
        raise ValueError(
            "compress_e2m1_stack wants uint8 [E, n_out, k/2], "
            f"got {packed_stack.dtype} {tuple(packed_stack.shape)}"
        )
    if 2 * int(packed_stack.shape[2]) != int(k):
        raise ValueError(
            f"packed k mismatch: shape {tuple(packed_stack.shape)} vs k={k}"
        )
    ext = _load_extension()
    return [
        ext.sparse_compress_packed(packed_stack[int(e)].contiguous(), int(k))
        for e in range(packed_stack.shape[0])
    ]


def refill_e2m1_slots(
    slots: list,
    packed_stack: torch.Tensor,
    k: int,
) -> list:
    """In-place refill of existing compressed slots (CUDA-graph safe)."""
    blobs = compress_e2m1_stack(packed_stack, k)
    if len(slots) != len(blobs):
        return blobs
    for slot, blob in zip(slots, blobs):
        if slot.shape != blob.shape or slot.data_ptr() == blob.data_ptr():
            return blobs
        slot.copy_(blob)
    return slots


def _compressed_for_stack(packed_stack: torch.Tensor, k: int) -> list:
    key = (packed_stack.data_ptr(), tuple(packed_stack.shape))
    hit = _COMPRESSED_CACHE.get(key)
    if hit is not None:
        ref, blobs = hit
        if ref() is packed_stack:
            return blobs
    ext = _load_extension()
    blobs = [
        ext.sparse_compress_packed(packed_stack[e].contiguous(), k)
        for e in range(packed_stack.shape[0])
    ]
    if len(_COMPRESSED_CACHE) >= _COMPRESSED_CACHE_MAX:
        _COMPRESSED_CACHE.pop(next(iter(_COMPRESSED_CACHE)))
    _COMPRESSED_CACHE[key] = (weakref.ref(packed_stack), blobs)
    return blobs


_ALPHA_CACHE: dict = {}


def _alphas_list(alphas: torch.Tensor) -> list:
    key = (alphas.data_ptr(), alphas.numel())
    hit = _ALPHA_CACHE.get(key)
    if hit is not None:
        ref, vals = hit
        if ref() is alphas:
            return vals
    vals = alphas.detach().float().cpu().tolist()
    if len(_ALPHA_CACHE) >= 12:
        _ALPHA_CACHE.pop(next(iter(_ALPHA_CACHE)))
    _ALPHA_CACHE[key] = (weakref.ref(alphas), vals)
    return vals


_LAYOUT_CACHE: dict = {}


def _grouped_layout(offsets: torch.Tensor, counts: torch.Tensor) -> dict:
    """One CPU sync per unique routing, reused across the 6+ projection
    calls (fwd + recompute, up/gate/down) that share it within a step."""
    key = (offsets.data_ptr(), counts.data_ptr(), counts.numel())
    hit = _LAYOUT_CACHE.get(key)
    if hit is not None:
        if hit["ref_off"]() is offsets and hit["ref_cnt"]() is counts:
            return hit
    dev = counts.device
    off = offsets.cpu().tolist()
    cnt = counts.cpu().tolist()
    pad_cnt = [(c + 255) // 256 * 256 if c > 0 else 0 for c in cnt]
    pad_off = []
    run = 0
    for c in pad_cnt:
        pad_off.append(run)
        run += c
    src_parts, dst_parts, exp_parts, loc_parts = [], [], [], []
    for e, c in enumerate(cnt):
        if c <= 0:
            continue
        ar = torch.arange(c, device=dev)
        src_parts.append(ar + off[e])
        dst_parts.append(ar + pad_off[e])
        exp_parts.append(torch.full((c,), e, dtype=torch.long, device=dev))
        loc_parts.append(ar)
    lay = {
        "ref_off": weakref.ref(offsets),
        "ref_cnt": weakref.ref(counts),
        "pad_off_t": torch.tensor(pad_off, dtype=torch.long, device=dev),
        "off": off,
        "cnt": cnt,
        "pad_off": pad_off,
        "pad_cnt": pad_cnt,
        "total_pad": run,
        "src": torch.cat(src_parts) if src_parts else None,
        "dst": torch.cat(dst_parts) if dst_parts else None,
        "row_expert": torch.cat(exp_parts) if exp_parts else None,
        "row_local": torch.cat(loc_parts) if loc_parts else None,
    }
    if len(_LAYOUT_CACHE) >= 8:
        _LAYOUT_CACHE.pop(next(iter(_LAYOUT_CACHE)))
    _LAYOUT_CACHE[key] = lay
    return lay


_QUANT_CACHE: dict = {}


def _quantized_scratch(x: torch.Tensor, lay: dict) -> tuple:
    """Aligned-scratch NVFP4 quantization, reused when the same activation
    feeds multiple projections (up and gate share x exactly)."""
    key = (x.data_ptr(), tuple(x.shape), id(lay))
    hit = _QUANT_CACHE.get(key)
    if hit is not None:
        ref, xq, xs = hit
        if ref() is x:
            return xq, xs
    ext = _load_extension()
    if lay["src"] is not None:
        scratch = ext.gather_rows(
            x.contiguous(), lay["src"], lay["dst"], lay["total_pad"]
        )
    else:
        scratch = torch.zeros(
            max(lay["total_pad"], 1), int(x.shape[1]),
            dtype=torch.bfloat16, device=x.device,
        )
    xq, xs = ext.nvfp4_quantize(scratch)
    if len(_QUANT_CACHE) >= 6:
        _QUANT_CACHE.pop(next(iter(_QUANT_CACHE)))
    _QUANT_CACHE[key] = (weakref.ref(x), xq, xs)
    return xq, xs


_UNIT_SCALE_CACHE: dict = {}


def _unit_scales_for(n_out: int, k: int, device: torch.device) -> torch.Tensor:
    key = (n_out, k, str(device))
    hit = _UNIT_SCALE_CACHE.get(key)
    if hit is None:
        c_pad = -(-(k // 32) // 4) * 4
        n_pad = -(-n_out // 128) * 128
        hit = torch.full(
            (n_pad * c_pad,), 0x38, dtype=torch.uint8, device=device
        )
        _UNIT_SCALE_CACHE[key] = hit
    return hit


_MQUANT_CACHE: dict = {}
_PREWARMED: set = set()


def _mapped_quantized(x: torch.Tensor, lay: dict) -> tuple:
    key = (x.data_ptr(), tuple(x.shape), id(lay))
    hit = _MQUANT_CACHE.get(key)
    if hit is not None:
        ref, xq, xs = hit
        if ref() is x:
            return xq, xs
    ext = _load_extension()
    xq, xs = ext.nvfp4_quantize_mapped(
        x.contiguous(), lay["src"], lay["row_local"], lay["row_expert"],
        lay["pad_off_t"], lay["total_pad"],
    )
    if len(_MQUANT_CACHE) >= 6:
        _MQUANT_CACHE.pop(next(iter(_MQUANT_CACHE)))
    _MQUANT_CACHE[key] = (weakref.ref(x), xq, xs)
    return xq, xs


@torch.no_grad()
def sparse_fp4_grouped_linear(
    x: torch.Tensor,
    packed_stack: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    compressed_blobs: list | None = None,
) -> torch.Tensor:
    """Grouped expert linear on the cuSPARSELt sparse-NVFP4 path.

    Heavily amortized: routing layout and the aligned-scratch NVFP4
    quantization are memoized per step (up/gate share both), the expert
    loop + transpose-scatter run in one C++ call with pooled outputs, and
    every (n_out, k, m-bucket) plan is algorithm-searched once on real
    operands with per-alg workspace sizing.
    """
    if alphas.ndim == 2:
        from mesh.model.row_scales import scale_grouped_input
        base = sparse_fp4_grouped_linear(x, packed_stack,
            torch.ones(alphas.shape[0], device=alphas.device), offsets, counts,
            output_features=output_features, compressed_blobs=compressed_blobs)
        if alphas.shape[1] != base.shape[1]:
            raise ValueError("row scales must match the logical output width (padded physical N)")
        return scale_grouped_input(base, alphas, offsets, counts)
    ext = _load_extension()
    k = int(x.shape[1])
    lay = _grouped_layout(offsets, counts)
    if lay["src"] is None:
        return torch.zeros(
            x.shape[0], output_features, dtype=torch.bfloat16, device=x.device
        )
    if k % 128 == 0 and os.environ.get("MESH_SPARSE_FP4_DIRECT", "1") == "1":
        pw_key = (output_features, k)
        if pw_key not in _PREWARMED:
            # Build + tune EVERY m-bucket plan eagerly so nothing allocates
            # or tunes inside a later CUDA-graph capture.
            buckets = list(range(16, 513, 16)) + list(range(768, 8193, 256))
            ext.sparse_fp4_prewarm(output_features, k, buckets)
            _PREWARMED.add(pw_key)
        # Direct path: in-place mapped quantize + col-C GEMMs writing y
        # rows straight — no gather, no pool, no scatter.
        xq, xs = _mapped_quantized(x, lay)
        blobs = (
            compressed_blobs
            if compressed_blobs is not None
            else _compressed_for_stack(packed_stack, k)
        )
        return ext.sparse_fp4_grouped_direct(
            xq, xs,
            blobs,
            _alphas_list(alphas),
            lay["off"], lay["cnt"], lay["pad_off"],
            int(x.shape[0]), output_features, k,
        )
    xq, xs = _quantized_scratch(x, lay)
    blobs = (
        compressed_blobs
        if compressed_blobs is not None
        else _compressed_for_stack(packed_stack, k)
    )
    unit = _unit_scales_for(output_features, k, x.device)
    key = ("gpu_meta", id(lay))
    meta = lay.get(key)
    if meta is None:
        pool_off = []
        run = 0
        for m in lay["pad_cnt"]:
            pool_off.append(run)
            run += output_features * m
        meta = {}
        lay[key] = meta
    dev_key = int(output_features)
    dm = meta.get(dev_key)
    if dm is None:
        pool_off = []
        run = 0
        for m in lay["pad_cnt"]:
            pool_off.append(run)
            run += output_features * m
        dm = (
            torch.tensor(pool_off, dtype=torch.long, device=x.device),
            torch.tensor(lay["pad_cnt"], dtype=torch.long, device=x.device),
        )
        meta[dev_key] = dm
    pool_off_t, m_e_t = dm
    row_global = lay["src"]
    return ext.sparse_fp4_grouped(
        xq,
        xs,
        blobs,
        _alphas_list(alphas),
        lay["pad_off"],
        lay["pad_cnt"],
        lay["row_expert"],
        lay["row_local"],
        row_global,
        pool_off_t,
        m_e_t,
        int(x.shape[0]),
        output_features,
        k,
        unit,
    )
