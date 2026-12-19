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
    src = pathlib.Path(__file__).parent / "csrc" / "dense_batched.cu"
    _EXT = cpp_extension.load(
        name="sparknet_s12_dense_batched",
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



def dense_dgrad_native_batched(dy, weights, output_dim, weight_alpha, seed0, seed_stride=1009):
    return load_extension().dense_dgrad_native_batched(dy.to(torch.bfloat16).contiguous(),
        weights, output_dim, weight_alpha, seed0, seed_stride)


def install_native_backend(backend):
    """Opt-in conversion of one already constructed PackedFP4Backend.

    Call outside timing and only after this candidate's qualification receipt.
    Transposes are repacked one projection at a time; original base attributes
    and reference lists become views, so persistent weight bytes do not double.
    """
    import types
    banks = {}
    for which in ('up', 'dn'):
        old = backend.transposes[which]
        shape = old[0].shape
        bank = torch.stack([t.reshape(-1) for t in old])
        views = [bank[i].reshape(shape) for i in range(len(old))]
        for base, view in zip(backend.bases, views):
            setattr(base, '_' + which + 'T_packed', view)
        backend.transposes[which] = views
        banks[which] = bank
    backend.native_transpose_banks = banks
    previous = backend.backward
    def backward(self, dy, counts, which, step):
        seed = (0x13579BDF + step * 1000003 + self.first_expert_id * 1009 + (which == 'dn') * 17) & 0xffffffff
        return dense_dgrad_native_batched(dy, self.native_transpose_banks[which],
            self.dims[which][1], self.alphas[which], seed)
    backend.backward = types.MethodType(backward, backend)
    return previous
