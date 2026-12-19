"""Session12 opt-in GPU-resident FP4 expert dgrad on DGX Spark SM121a.

Original FP4 SR numerics, device amax/power-of-two scale and CUTLASS alpha_ptr.
The staged helper batches preprocessing across experts but retains individual
native GEMMs. See README.md and measured JSON receipts. Production is untouched.
"""
from __future__ import annotations

import functools
import os
import pathlib

import torch

_EXT = None


def _cutlass_dir() -> str:
    d = os.environ["MESH_CUTLASS_DIR"]
    if not os.path.isdir(os.path.join(d, "include", "cutlass")):
        raise RuntimeError(f"CUTLASS tree not found at {d} (set MESH_CUTLASS_DIR)")
    return d


def _pin_cuda_home() -> None:
    """GB10 build law: sparse kernels built by CUDA 13.3 fail module load on driver 610.43.
    torch.utils.cpp_extension resolves CUDA_HOME at IMPORT time, so this must run first."""
    from .toolchain import require_cuda_home
    require_cuda_home()


def load_extension(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    _pin_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1a")
    from torch.utils import cpp_extension  # after CUDA_HOME is pinned (import-time discovery)

    root = _cutlass_dir()
    src = pathlib.Path(__file__).parent / "csrc" / "device_backward.cu"
    _EXT = cpp_extension.load(
        name="sparknet_s12_device_backward",
        sources=[str(src)],
        extra_include_paths=[f"{root}/include", f"{root}/tools/util/include"],
        extra_cflags=["-O3", "-std=c++17"],
        extra_ldflags=["-lcuda"],  # CUTLASS TMA descriptor path calls the driver API
        extra_cuda_cflags=[
            "-O3", "-DNDEBUG", "-std=c++17", "--expt-relaxed-constexpr",
            "-DCUTLASS_VERSIONS_GENERATED", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1", "-ftemplate-backtrace-limit=0",
            "-Xcompiler=-fno-strict-aliasing",
        ],
        verbose=verbose,
    )
    return _EXT



def dense_dgrad(dy, packed_transpose, output_dim, weight_alpha, seed):
    """Exact existing FP4 STE dgrad, without a CUDA scalar-to-host transfer."""
    dy = dy.to(torch.bfloat16).contiguous()
    if dy.data_ptr() % 16:
        dy = dy.clone()
    if dy.shape[0] == 0:
        return dy.new_empty((0, output_dim))
    ext = load_extension()
    q, sf, scale_alpha = ext.quantize_b_dense_device(dy, output_dim, True, seed, weight_alpha)
    return ext.dense_gemm_device(packed_transpose, output_dim, dy.shape[1], q, sf,
                                 dy.shape[0], scale_alpha, 1, 8)

def dense_dgrad_batched(dy, packed_transposes, output_dim, weight_alpha, seed0, seed_stride=1009):
    """Padded expert-major [E,T,K] input; padded rows MUST be zero before amax.

    Exact original SR offset restarts at each expert, seed=seed0+eid*seed_stride.
    This stages preprocessing together but still uses one native GEMM per expert.
    """
    return load_extension().dense_dgrad_batched(dy.to(torch.bfloat16).contiguous(),
        packed_transposes, output_dim, weight_alpha, seed0, seed_stride)

class FrozenLinearDevice(torch.autograd.Function):
    """Drop-in replacement for session10 train_path.FrozenLinear.

    Forward is unchanged and uses the caller's existing extension. Backward
    executes the exact old FP4 algorithm with GPU-resident scale and alpha.
    """
    @staticmethod
    def forward(ctx, x, base, which, seed, module):
        ext = module.load_extension()
        x = x.contiguous()
        outdim, indim = (base.W, base.Din) if which == 'up' else (base.Dout, base.W)
        ctx.empty = x.shape[0] == 0
        ctx.indim = indim
        if ctx.empty:
            return x.new_empty((0, outdim))
        q, sf = ext.quantize_b(x, outdim)
        y = ext.sparse_down(getattr(base, which + '_A'), getattr(base, which + '_E'),
            outdim, indim, q, sf, x.shape[0], getattr(base, 'alpha_' + which))
        ctx.base, ctx.which, ctx.seed = base, which, seed
        return y

    @staticmethod
    def backward(ctx, dy):
        if ctx.empty:
            return dy.new_empty((0, ctx.indim)), None, None, None, None
        base, which = ctx.base, ctx.which
        indim = base.Din if which == 'up' else base.W
        dx = dense_dgrad(dy, getattr(base, which + 'T_packed'), indim,
                         getattr(base, 'alpha_' + which), ctx.seed)
        return dx, None, None, None, None


def patch_frozen_linear(train_path):
    """Explicit experiment-only installation; caller retains original for restore."""
    previous = train_path.FrozenLinear
    train_path.FrozenLinear = FrozenLinearDevice
    return previous
