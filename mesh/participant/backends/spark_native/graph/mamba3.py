"""Mamba-3 layer wrapper with conditional import.

Requires mamba-ssm>=2.3.2 (CUDA only). When not available,
MAMBA3_AVAILABLE is False and constructing a Mamba3Layer raises RuntimeError.
For CPU testing, use the stub via MeshModel(config, use_mamba_stub=True).
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


_MIMO_FP32_PARAMS = frozenset(
    {
        "dt_bias",
        "B_bias",
        "C_bias",
        "mimo_x",
        "mimo_z",
        "mimo_o",
        "D",
    }
)
"""Parameters that the TileLang MIMO kernel requires in float32.

The kernel signature (mamba3_mimo_fwd.py) uses mixed dtypes:
  - Activations (Q, K, V, Z): bfloat16 (the `dtype` param, default 'bfloat16')
  - MIMO projections/biases: hardcoded T.float32 (Q_BIAS, K_BIAS, MIMO_V, etc.)

Only these small params (~160KB/layer) need fp32. The large weights
(in_proj, out_proj, norms) stay in bfloat16 as the kernel expects.
"""


def _mimo_float32_hook(module, args):
    """Pre-forward hook: selectively upcast MIMO params to float32.

    Only converts the parameters that the TileLang kernel requires in fp32
    (dt_bias, B_bias, C_bias, mimo_x, mimo_z, mimo_o, D). Large weights
    (in_proj, out_proj, norms) stay in bfloat16 — the kernel handles them
    via the dtype parameter.

    Idempotent: no-op once params are already float32.
    """
    for name, param in module.named_parameters(recurse=False):
        if name in _MIMO_FP32_PARAMS and param.dtype != torch.float32:
            param.data = param.data.float()


try:
    # Suppress TileLang kernel cache warnings (fires on every Mamba3 fwd/bwd layer,
    # ~8000+ warnings per step, 43% of log output). These are informational only —
    # "Found kernel in memory cache" is expected behavior, not a bug.
    import logging as _logging

    _logging.getLogger("TileLang").setLevel(_logging.ERROR)
    _logging.getLogger("tilelang.cache.kernel_cache").setLevel(_logging.ERROR)

    from mamba_ssm.modules.mamba3 import Mamba3

    MAMBA3_AVAILABLE = True

    # Monkey-patch TileLang MIMO backward bb_threads based on hardware.
    # Default (256) requires 110880 bytes of dynamic shared memory,
    # exceeding L40S/Ada Lovelace (sm_89) limit of ~99KB per block.
    # B300/Blackwell (sm_103) has ~192KB — default 256 threads is fine.
    try:
        from mamba_ssm.ops.tilelang.mamba3 import mamba3_mimo_bwd as _bwd_mod
        from mamba_ssm.ops.tilelang.mamba3 import mamba3_mimo as _mimo_mod
        import functools

        _orig_bwd = _bwd_mod.mamba_mimo_bwd_combined

        # Detect hardware capability once at import time. Allow explicit
        # overrides for SM120/Blackwell kernel sweeps because the upstream
        # MIMO backward default is not consistently optimal across head dims.
        _env_threads = os.getenv("MESH_MAMBA3_MIMO_BWD_THREADS")
        if torch.cuda.is_available():
            _major, _minor = torch.cuda.get_device_capability(0)
            if _major == 8 and _minor == 9:
                # SM_89 (L40S, Ada 6000): shared memory too small for 256 threads
                _default_bb_threads = 32
                _hw_label = f"sm_{_major}{_minor} (L40S/Ada)"
            elif _major == 12 and _minor == 0:
                # RTX Pro 6000 / Blackwell workstation/server (SM120) rejects
                # the 256-thread MIMO backward kernel's ~101KB dynamic shared
                # memory request in current TileLang builds. 128 is the highest
                # smoke-tested setting on this fleet.
                _default_bb_threads = 128
                _hw_label = f"sm_{_major}{_minor} (RTX Pro Blackwell)"
            elif _major >= 10:
                # SM_100/103 data-center Blackwell (B200/B300): use the faster
                # default unless MESH_MAMBA3_MIMO_BWD_THREADS overrides it.
                _default_bb_threads = 256
                _hw_label = f"sm_{_major}{_minor} (Blackwell)"
            else:
                # H100 (sm_90) and others: use default
                _default_bb_threads = 256
                _hw_label = f"sm_{_major}{_minor}"
        else:
            _default_bb_threads = 32
            _hw_label = "no-gpu"

        if _env_threads:
            try:
                _override_threads = int(_env_threads)
                if _override_threads in {32, 64, 128, 256}:
                    _default_bb_threads = _override_threads
                    _hw_label = f"{_hw_label}, env override"
                else:
                    logger.warning(
                        "Ignoring unsupported MESH_MAMBA3_MIMO_BWD_THREADS=%s; "
                        "expected one of 32, 64, 128, 256",
                        _env_threads,
                    )
            except ValueError:
                logger.warning("Ignoring invalid MESH_MAMBA3_MIMO_BWD_THREADS=%r", _env_threads)

        @functools.wraps(_orig_bwd)
        def _patched_bwd(*args, bb_threads=_default_bb_threads, bb_num_stages=0, **kwargs):
            return _orig_bwd(*args, bb_threads=bb_threads, bb_num_stages=bb_num_stages, **kwargs)

        _bwd_mod.mamba_mimo_bwd_combined = _patched_bwd
        _mimo_mod.mamba_mimo_bwd_combined = _patched_bwd
        logger.info(f"Patched MIMO backward: bb_threads={_default_bb_threads} ({_hw_label})")
    except Exception as e:
        logger.warning(f"Failed to patch MIMO backward bb_threads: {e}")

except ImportError:
    MAMBA3_AVAILABLE = False


class _Mamba3ManualCheckpoint(torch.autograd.Function):
    """Manual activation checkpointing for Mamba3Layer.

    torch.utils.checkpoint doesn't work with MIMO:
    - use_reentrant=False: errors on MIMO's repeated ctx.saved_tensors access
    - use_reentrant=True: deadlocks in multi-rank training (rank divergence)

    This manually implements the checkpoint pattern: forward runs under no_grad
    (saving only the input), backward re-runs forward with enable_grad and
    backprops through it. The MIMO kernel's internal autograd function works
    normally during the re-run since it's in a standard enable_grad context,
    not wrapped by checkpoint's special unpack hooks.
    """

    @staticmethod
    def forward(ctx, module, x, cu_seqlens):
        ctx.module = module
        ctx.input_device = x.device
        ctx.input_dtype = x.dtype
        offload = bool(getattr(module, "checkpoint_offload_to_cpu", False)) and x.is_cuda
        ctx.offloaded_to_cpu = offload
        if offload:
            try:
                x_saved = torch.empty_strided(
                    x.size(),
                    x.stride(),
                    dtype=x.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                x_saved.copy_(x.detach(), non_blocking=True)
            except Exception as exc:
                logger.warning(f"Mamba checkpoint CPU offload failed; keeping input on GPU: {exc}")
                x_saved = x
                ctx.offloaded_to_cpu = False
        else:
            x_saved = x
        ctx.save_for_backward(x_saved)
        # cu_seqlens may be None; save as attribute to avoid save_for_backward issues
        ctx.cu_seqlens = cu_seqlens
        with torch.no_grad():
            return module._forward_impl(x, cu_seqlens)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if ctx.offloaded_to_cpu:
            x = x.to(device=ctx.input_device, dtype=ctx.input_dtype, non_blocking=True)
        with torch.enable_grad():
            x_recompute = x.detach().requires_grad_(True)
            out = ctx.module._forward_impl(x_recompute, ctx.cu_seqlens)
        torch.autograd.backward(out, grad_output)
        return None, x_recompute.grad, None


class Mamba3Layer(nn.Module):
    """Pre-norm residual wrapper around Mamba-3.

    Args:
        d_model: Model dimension.
        d_state: SSM state dimension.
        expand: Expansion factor for inner dimension.
        headdim: Head dimension.
        is_mimo: Enable MIMO (Multi-Input Multi-Output) mode.
        mimo_rank: MIMO rank (number of input/output heads).
        rope_fraction: Fraction of head dim to apply RoPE to.
        chunk_size: Chunk size for structured state computation.
        norm_eps: RMSNorm epsilon.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 64,
        is_mimo: bool = False,
        mimo_rank: int = 4,
        rope_fraction: float = 0.5,
        chunk_size: int = 16,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not MAMBA3_AVAILABLE:
            raise RuntimeError(
                "mamba-ssm>=2.3.2 is not installed. Install it for GPU usage, "
                "or use MeshModel(config, use_mamba_stub=True) for CPU testing."
            )

        from mesh.participant.backends.spark_native.graph.hybrid import RMSNorm

        self.norm = RMSNorm(d_model, eps=norm_eps)

        # Build Mamba-3 with MIMO if requested. No probe forward — TileLang
        # JIT compilation leaks ~30GB+ of non-PyTorch GPU memory through
        # TVM/CUDA driver APIs, OOMing 40GB A100s before model.to(device).
        # Instead, we trust that MIMO construction succeeds and handle any
        # runtime kernel failure via the except fallback below.
        self._use_mimo = False
        try:
            self.mamba = Mamba3(
                d_model=d_model,
                d_state=d_state,
                expand=expand,
                headdim=headdim,
                is_mimo=is_mimo,
                mimo_rank=mimo_rank,
                rope_fraction=rope_fraction,
                chunk_size=chunk_size,
            )
            if is_mimo:
                self._use_mimo = True
                # Register hook to keep mamba in float32 under FSDP.
                # Note: under FSDP with float32 MixedPrecision (see
                # trainer._wrap_fsdp), the hook is removed — FSDP handles
                # dtype directly. The hook remains for non-FSDP usage.
                self.mamba.register_forward_pre_hook(_mimo_float32_hook)
        except Exception as exc:
            if is_mimo:
                # NEVER silently fall back to SISO in multi-composer runs.
                # SISO has 3 fewer params per layer (no mimo_x/z/o), which
                # changes the model structure and causes Phase 2 MISMATCH
                # at the syncer startup barrier.
                raise RuntimeError(
                    f"Mamba3 MIMO construction failed; refusing SISO fallback "
                    f"because it changes parameter structure (adds mimo_x/z/o). "
                    f"Fix the underlying issue: {type(exc).__name__}: {exc}"
                ) from exc
            else:
                raise

    def _forward_impl(
        self,
        x: torch.Tensor,
        cu_seqlens: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        """Core forward logic (called directly or via gradient checkpointing)."""
        B, S, D = x.shape
        # Mamba-3 MIMO varlen mode requires batch=1. When B>1 and cu_seqlens
        # is provided, flatten (B, S, D) → (1, B*S, D) before the kernel and
        # reshape back after. cu_seqlens already describes document boundaries
        # across the flattened total_len = B*S.
        _needs_flatten = cu_seqlens is not None and B > 1

        h = self.norm(x)
        if _needs_flatten:
            h = h.reshape(1, B * S, D)

        if self._use_mimo:
            # Older mamba-ssm MIMO varlen kernels could hit:
            #   "Chunk mapping overflow for seq N: [a, b) vs nchunks=K"
            # Keep the historic safe default, but allow enabling cu_seqlens when
            # running a mamba-ssm build with the varlen MIMO fix.
            _use_mimo_cu = _env_flag("MESH_MAMBA3_MIMO_CUSEQLENS", default=False)
            _mimo_cu = cu_seqlens if _use_mimo_cu else None
            # MIMO kernel (TileLang) requires fp32 for dt_bias, B_bias, C_bias,
            # mimo_x, mimo_z, mimo_o, D — handled by _mimo_float32_hook.
            # Keep h in model dtype (bf16) for in_proj compatibility. The MIMO
            # hook ensures internal params are fp32; the kernel handles mixed
            # precision internally via its own casts.
            if not hasattr(self, "_mimo_checked"):
                # Verify only the params that TileLang requires in fp32.
                _mimo_float32_hook(self.mamba, None)
                for pn in _MIMO_FP32_PARAMS:
                    p = getattr(self.mamba, pn, None)
                    if p is not None and p.dtype != torch.float32:
                        logger.warning(f"MIMO param {pn} is {p.dtype}, expected float32")
                logger.info(
                    f"MIMO fwd check: input={h.shape} {h.dtype} "
                    f"device={h.device} "
                    f"cu_seqlens={'enabled' if _mimo_cu is not None else 'disabled'}"
                )
                self._mimo_checked = True
            h = self.mamba(h, cu_seqlens=_mimo_cu).to(x.dtype)
        else:
            h = self.mamba(h, cu_seqlens=cu_seqlens)

        if _needs_flatten:
            h = h.reshape(B, S, D)
        return x + h

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        """Forward pass with pre-norm and residual.

        Args:
            x: (batch, seq_len, d_model)
            cu_seqlens: Cumulative sequence lengths for packed batches.
                        Passed to Mamba3/Mamba2 to reset SSM state at
                        document boundaries.

        Returns:
            (batch, seq_len, d_model)
        """
        if getattr(self, "gradient_checkpointing", False) and self.training:
            return _Mamba3ManualCheckpoint.apply(self, x, cu_seqlens)
        return self._forward_impl(x, cu_seqlens)


def compile_mamba3_wrapper_modules(
    model: nn.Module,
    *,
    mode: str = "default",
    compile_bc_norm: bool = False,
) -> int:
    """Compile stable Mamba-3 wrapper submodules without tracing TileLang SSM.

    The Mamba-3 MIMO recurrence is a custom TileLang autograd function and is
    not a good whole-layer torch.compile target today. The surrounding wrapper
    still launches regular PyTorch/norm/linear work around every TileLang call.
    Use Inductor's default mode: reduce-overhead/CUDA-graph capture is unsafe
    with the manual checkpoint replay because graph outputs can be overwritten
    before the recompute pass consumes them.
    """
    if not hasattr(torch, "compile"):
        return 0

    n_compiled = 0
    for layer in getattr(model, "layers", []):
        if not isinstance(layer, Mamba3Layer):
            continue

        layer.norm.forward = torch.compile(layer.norm.forward, mode=mode, dynamic=False)
        n_compiled += 1

        mamba = getattr(layer, "mamba", None)
        if mamba is None:
            continue
        for name in ("in_proj", "out_proj"):
            mod = getattr(mamba, name, None)
            if mod is not None and hasattr(mod, "forward"):
                mod.forward = torch.compile(mod.forward, mode=mode, dynamic=False)
                n_compiled += 1

        if compile_bc_norm:
            for name in ("B_norm", "C_norm"):
                mod = getattr(mamba, name, None)
                if mod is not None and hasattr(mod, "forward"):
                    mod.forward = torch.compile(mod.forward, mode=mode, dynamic=False)
                    n_compiled += 1

    return n_compiled
