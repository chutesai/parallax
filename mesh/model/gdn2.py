"""Gated DeltaNet-2 style recurrent mixer.

This is a conservative PyTorch reference implementation intended for model
experiments and DDP baselines.  Production throughput should use a fused scan
kernel, but the parameterization matches the GDN2 update closely enough to
evaluate architecture quality without carrying the Mamba-3 sync path.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib.util
import os
import pathlib
import sys
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mesh.model.gdn2_onorm import (
    DEFAULT_EPS,
    RMSNormSwishGateFloor,
    assert_onorm_env,
    normalize_output,
    validate_onorm,
)
from mesh.model.fp8_trunk import fp8_linear, installed_family_enabled
from mesh.model.gdn2_limits import (
    KAPPA_GDN2_BETA_MAX,
    KAPPA_GDN2_MIN_DECAY,
    assert_forward_pinned_limit_strings,
    install_pinned_gdn2_limit_env,
    validate_gdn2_limits,
)
from mesh.model import doc_context


_FORCE_GDN2_RECOMPUTE = contextvars.ContextVar(
    "mesh_force_gdn2_recompute",
    default=False,
)
_GDN2_INSTANCE_COUNT = 0


def _install_disable_recompute(module) -> None:
    """Select the GDN2 saved-intermediate policy without editing the fork.

    The chutesai fork exposes disable_recompute as a chunk_gdn2 kwarg (keep WY
    intermediates for backward instead of recomputing; speed<->memory) but the
    layer's forward does not thread it. ``MESH_GDN2_DISABLE_RECOMPUTE=0`` opts
    out. A positive ``MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN`` keeps the fast
    saved-intermediate path only through that sequence length and recomputes
    above it; zero preserves the historical always-save behavior.
    """

    if os.environ.get("MESH_GDN2_DISABLE_RECOMPUTE", "1") != "1":
        return
    fn = getattr(module, "chunk_gdn2", None)
    if fn is None or getattr(fn, "_mesh_disable_recompute", False):
        return
    try:
        import inspect

        if "disable_recompute" not in inspect.signature(fn).parameters:
            return  # stock upstream without the kwarg
    except (TypeError, ValueError):
        return
    max_seq_len = int(
        os.environ.get("MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN", "0")
    )
    if max_seq_len < 0:
        raise ValueError(
            "MESH_GDN2_DISABLE_RECOMPUTE_MAX_SEQ_LEN must be non-negative"
        )
    @functools.wraps(fn)
    def wrapped(q, k, v, g, *args, **kwargs):
        disable_recompute = (
            max_seq_len == 0 or int(q.shape[1]) <= max_seq_len
        )
        if _FORCE_GDN2_RECOMPUTE.get():
            # A selected layer deliberately trades its saved WY intermediates
            # for backward recompute. Override even an inherited default so
            # the memory tier is deterministic.
            kwargs["disable_recompute"] = False
        else:
            kwargs.setdefault("disable_recompute", disable_recompute)
        return fn(q, k, v, g, *args, **kwargs)

    wrapped._mesh_disable_recompute = True  # type: ignore[attr-defined]
    module.chunk_gdn2 = wrapped
    if os.environ.get("MESH_GATEPROBE", "0") == "1":
        module.chunk_gdn2 = _wrap_gateprobe(module.chunk_gdn2)


_GATEPROBE_STATE = {"max": None, "calls": 0}
_LN2 = 0.6931471805599453


def _wrap_gateprobe(fn):
    """Track the max per-sub-chunk cumulative gate log2-range.

    This is the quantity the anchored-intra clamp bounds at 110 (exact until
    ~110, garbage by ~126-149).  g is the log-decay (<=0), so the cumulative
    sum within a sub-chunk is monotone and the range is -sum(g)/ln2 over each
    16-row sub-chunk. The running maximum stays on-device and is read only
    every 2000 calls, so the diagnostic does not serialize every layer call.
    """

    @functools.wraps(fn)
    def probed(q, k, v, g, *args, **kwargs):
        try:
            with torch.no_grad():
                t = g.shape[1] - (g.shape[1] % 16)
                if t > 0:
                    r = (-g[:, :t].float()).reshape(g.shape[0], t // 16, 16, *g.shape[2:]).sum(2)
                    cur = r.max() / _LN2
                    st = _GATEPROBE_STATE
                    st["calls"] += 1
                    running = st["max"]
                    if running is None or running.device != cur.device:
                        running = torch.zeros((), device=cur.device, dtype=torch.float32)
                        st["max"] = running
                    torch.maximum(running, cur, out=running)
                    if st["calls"] % 2000 == 0:
                        cur_value = float(cur.item())
                        max_value = float(running.item())
                        print(
                            f"[gateprobe] call={st['calls']} "
                            f"subchunk_gate_log2_range cur={cur_value:.1f} "
                            f"runmax={max_value:.1f}",
                            flush=True,
                        )
        except Exception:
            pass
        return fn(q, k, v, g, *args, **kwargs)

    return probed


def _load_nvidia_gdn2_class():
    """Load NVlabs GDN2 without importing the repo's top-level lit_gpt package."""

    try:
        from lit_gpt.gdn2 import GatedDeltaNet2 as nvidia_gdn2

        _install_disable_recompute(sys.modules["lit_gpt.gdn2"])
        return nvidia_gdn2
    except Exception:
        repo = pathlib.Path(os.environ.get("GDN2_REPO_DIR", "/opt/parallax/GatedDeltaNet-2"))
        module_path = repo / "lit_gpt" / "gdn2.py"
        if not module_path.exists():
            raise

        pkg = types.ModuleType("lit_gpt")
        pkg.__path__ = [str(repo / "lit_gpt")]  # type: ignore[attr-defined]
        sys.modules["lit_gpt"] = pkg
        sys.modules.pop("lit_gpt.gdn2", None)

        spec = importlib.util.spec_from_file_location("lit_gpt.gdn2", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load NVIDIA GDN2 module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["lit_gpt.gdn2"] = module
        spec.loader.exec_module(module)
        _install_disable_recompute(module)
        return module.GatedDeltaNet2


def install_fp8_projection_proxy(*, cached=False) -> None:
    """Patch the loaded module's namespace, never its pinned source file.

    The fleet pin has one F.linear (merged projection). Refuse a changed
    external implementation rather than silently intercept other projections.
    """
    import ast
    import inspect

    if os.environ.get("GDN2_FUSED_PROJ", "1") != "1":
        return
    module = sys.modules["lit_gpt.gdn2"]
    if (getattr(module.F, '_mesh_fp8_projection', False)
            and (not cached or getattr(module, '_mesh_fp8_cached_projection', False))):
        return
    tree = ast.parse(inspect.getsource(module))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "linear"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "F"]
    if len(calls) != 1 or not isinstance(calls[0].args[0], ast.Name) or calls[0].args[0].id != "hidden_states":
        raise RuntimeError("GDN2 FP8 requires the pinned single merged F.linear implementation")
    if cached and not getattr(module, '_mesh_fp8_cached_projection', False):
        # Add explicit buffer arguments at the one merged call. The original
        # torch.cat remains in the graph so its backward scatters bf16 dW to
        # the existing parameters. Never edit the pinned external source.
        import copy
        for cls_node in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            for method in (n for n in cls_node.body if isinstance(n, ast.FunctionDef)):
                if not any(n is calls[0] for n in ast.walk(method)):
                    continue
                method = copy.deepcopy(method)
                method.decorator_list = []
                for call in ast.walk(method):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                            and call.func.attr == 'linear' and isinstance(call.func.value, ast.Name)
                            and call.func.value.id == 'F'):
                        call.keywords.append(ast.keyword(arg='cache', value=ast.Call(
                            func=ast.Name(id='getattr', ctx=ast.Load()),
                            args=[ast.Name(id='self', ctx=ast.Load()),
                                  ast.Constant('_mesh_fp8_merged_cache'), ast.Constant(None)], keywords=[])))
                rewritten = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
                namespace = {}
                exec(compile(rewritten, inspect.getfile(module), 'exec'), vars(module), namespace)
                setattr(getattr(module, cls_node.name), method.name, namespace[method.name])
                module._mesh_fp8_cached_projection = True
        if not getattr(module, '_mesh_fp8_cached_projection', False):
            raise RuntimeError('Cannot bind cached GDN2 merged projection to its owning module')
    functional = types.ModuleType("lit_gpt.gdn2.fp8_functional")
    functional.__dict__.update(vars(F))
    real_linear = F.linear
    enabled = installed_family_enabled("gdn2")

    def linear(input, weight, bias=None, *, cache=None):
        if enabled:
            return fp8_linear(input, weight, bias, family="gdn2", cache=cache)
        return real_linear(input, weight, bias)

    functional.linear = linear
    functional._mesh_fp8_projection = True
    module.F = functional


@contextlib.contextmanager
def _bound_force_recompute(value: bool):
    token = _FORCE_GDN2_RECOMPUTE.set(bool(value))
    try:
        yield
    finally:
        _FORCE_GDN2_RECOMPUTE.reset(token)


def chunk_gdn2_source_identity() -> dict:
    """Path and SHA-256 of the loaded external ``chunk_gdn2.py`` (the long-
    context lifetime pin, mesh.model.longctx.GDN2_LIFETIME_CHUNK_SHA256)."""
    import hashlib

    _load_nvidia_gdn2_class()
    module = sys.modules.get("lit_gpt.gdn2_ops.chunk_gdn2")
    if module is None or not getattr(module, "__file__", None):
        raise ImportError("lit_gpt.gdn2_ops.chunk_gdn2 did not load with a source file")
    path = os.path.realpath(module.__file__)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    return {"path": path, "sha256": digest}


def install_segmentation(segment_tokens: int) -> dict:
    """Wrap the external ``chunk_gdn2`` with differentiable temporal
    segmentation (mesh.model.gdn2_segmented). Wraps OUTSIDE the
    disable-recompute policy wrapper so the per-segment calls inherit it.
    Idempotent for the same segment length; a different length refuses."""
    from mesh.model.gdn2_segmented import segmented_gdn2, validate_segment_tokens

    segment_tokens = validate_segment_tokens(segment_tokens)
    _load_nvidia_gdn2_class()
    module = sys.modules["lit_gpt.gdn2"]
    current = getattr(module, "chunk_gdn2", None)
    if current is None:
        raise ImportError("lit_gpt.gdn2 exposes no chunk_gdn2 to segment")
    installed = getattr(current, "_mesh_segment_tokens", None)
    if installed is not None:
        if installed != segment_tokens:
            raise RuntimeError(
                f"GDN2 segmentation already installed at {installed} tokens; "
                f"cannot change to {segment_tokens} in a live process"
            )
    else:
        # The forced-recompute policy is a contextvar the layer sets around
        # its forward only; the checkpoint replay (autograd thread) must see
        # the same value so the kernel saves identical intermediates.
        module.chunk_gdn2 = segmented_gdn2(
            current, segment_tokens,
            capture_policy=_FORCE_GDN2_RECOMPUTE.get,
            bind_policy=_bound_force_recompute,
        )
    return {"segment_tokens": segment_tokens, "carry": "full_gradient",
            "kernel_chunk_tokens": 64}


class _RMSNorm(nn.Module):
    # --prenorm-rms-floor (mesh/runtime/first_block_lane.install_prenorm_floor)
    # sets ``rms_floor`` on the configured layers' pre-norms only; 0 = the
    # historical forward verbatim (mesh/model/rms_floor.py).
    supports_rms_floor = True

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        from mesh.model.norm_gain import norm_gain_dtype

        # MESH_NORM_GAIN_FP32=1 (mesh/model/norm_gain.py): fp32 gain; unset,
        # the ambient default dtype (byte-identical).
        self.weight = nn.Parameter(torch.ones(d_model, dtype=norm_gain_dtype()))
        self.eps = eps
        self.rms_floor = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if getattr(self, "rms_floor", 0.0) > 0.0:
            from mesh.model.rms_floor import rms_norm_floored

            return rms_norm_floored(x, weight, self.eps, self.rms_floor)
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), weight, self.eps).to(x.dtype)
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * weight


class _FactoredLinear(nn.Module):
    """Low-rank replacement for an existing Linear module."""

    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        *,
        residual: bool = False,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        out_features, in_features = linear.weight.shape
        rank = min(int(rank), int(in_features), int(out_features))
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = rank
        self.residual = bool(residual)

        weight = linear.weight.detach()
        dtype = weight.dtype
        device = weight.device
        if self.residual:
            self.register_buffer("base_weight", weight.clone())
            self.left = nn.Parameter(torch.zeros(out_features, rank, dtype=dtype, device=device))
            right = torch.empty(rank, in_features, dtype=torch.float32, device=device)
            nn.init.normal_(right, mean=0.0, std=1.0 / max(1.0, float(in_features)) ** 0.5)
            self.right = nn.Parameter(right.to(dtype=dtype))
        else:
            # The model is often constructed under bf16 default dtype.  Compute
            # the SVD in fp32 on CPU for portability, then cast factors back.
            w_cpu = weight.float().cpu()
            u, s, vh = torch.linalg.svd(w_cpu, full_matrices=False)
            root = s[:rank].clamp_min(0.0).sqrt()
            left = u[:, :rank] * root.unsqueeze(0)
            right = root.unsqueeze(1) * vh[:rank, :]
            self.left = nn.Parameter(left.to(device=device, dtype=dtype))
            self.right = nn.Parameter(right.to(device=device, dtype=dtype))
            self.register_buffer("base_weight", None)

        if linear.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(linear.bias.detach().clone())

    @property
    def weight(self) -> torch.Tensor:
        low_rank = self.left @ self.right
        if self.residual:
            return self.base_weight + low_rank
        return low_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class GatedDeltaNet2Layer(nn.Module):
    """GDN2 mixer with decoupled decay, erase, and write gates.

    For each head and token, the recurrent state is updated as:

        S = (I - k (b * k)^T) D S + k (w * v)^T
        y = q^T S

    where D is a channel-wise decay, b is the erase gate, and w is the write
    gate.  q and k are L2-normalized for stability; the state is carried in
    fp32 even under bf16/fp16 training.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        chunk_size: int = 64,
        decay_bias: float = 2.0,
        erase_bias: float = 0.0,
        write_bias: float = 0.0,
        write_gate_groups: int = 0,
        factored_projections: str = "",
        factored_rank: int = 0,
        factored_residual: bool = False,
        beta_max: float | None = None,
        min_decay: float | None = None,
        onorm_eps: float = DEFAULT_EPS,
        onorm_rms_floor: float = 0.0,
    ) -> None:
        super().__init__()
        global _GDN2_INSTANCE_COUNT

        self._mesh_instance_index = _GDN2_INSTANCE_COUNT
        _GDN2_INSTANCE_COUNT += 1
        recompute_period = int(
            os.environ.get("MESH_GDN2_RECOMPUTE_INSTANCE_PERIOD", "0")
        )
        recompute_phase = int(
            os.environ.get("MESH_GDN2_RECOMPUTE_INSTANCE_PHASE", "0")
        )
        if recompute_period < 0:
            raise ValueError(
                "MESH_GDN2_RECOMPUTE_INSTANCE_PERIOD must be non-negative"
            )
        if recompute_period and not 0 <= recompute_phase < recompute_period:
            raise ValueError(
                "MESH_GDN2_RECOMPUTE_INSTANCE_PHASE must be in "
                "[0, period)"
            )
        self._mesh_force_recompute = bool(
            recompute_period
            and self._mesh_instance_index % recompute_period
            == recompute_phase
        )
        if n_heads <= 0 or head_dim <= 0:
            raise ValueError("n_heads and head_dim must be positive")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.chunk_size = max(1, int(chunk_size))
        self._fast_impl: nn.Module | None = None
        self.write_gate_groups = int(write_gate_groups)
        if self.write_gate_groups < 0:
            raise ValueError("write_gate_groups must be >= 0")
        self.write_heads = n_heads
        self.write_head_dim = head_dim
        self._write_gate_hook: torch.utils.hooks.RemovableHandle | None = None
        self.factored_projection_families = self._parse_factored_projection_families(
            factored_projections
        )
        self.factored_rank = int(factored_rank)
        self.factored_residual = bool(factored_residual)
        if self.factored_projection_families and self.factored_rank <= 0:
            raise ValueError("factored_rank must be >0 when factored_projections is set")

        # None is the historical kappa pair. MESH_GDN2_* is resolved when the
        # trainer builds a new config, not on the layer, so a saved config
        # cannot be rewritten by the ambient env. min_decay is the pinned
        # softplus floor (GDN2_GATE_MIN_DECAY). The reference scan has no
        # A_log / dt / softplus and rejects a nonzero floor below.
        if beta_max is None:
            beta_max = KAPPA_GDN2_BETA_MAX
        if min_decay is None:
            min_decay = KAPPA_GDN2_MIN_DECAY
        self.beta_max, self.min_decay = validate_gdn2_limits(beta_max, min_decay)
        self.onorm_eps, self.onorm_rms_floor = validate_onorm(onorm_eps, onorm_rms_floor)
        assert_onorm_env(self.onorm_eps, self.onorm_rms_floor)

        require_fast = os.environ.get("MESH_REQUIRE_FAST_GDN2", "0") == "1"
        try:
            _NvidiaGatedDeltaNet2 = _load_nvidia_gdn2_class()

            self.norm = _RMSNorm(d_model)
            self._fast_impl = _NvidiaGatedDeltaNet2(
                hidden_size=d_model,
                head_dim=head_dim,
                num_heads=n_heads,
                mode="chunk",
                use_short_conv=True,
                conv_size=4,
                conv_bias=False,
                norm_eps=self.onorm_eps,
            )
            self.write_heads = int(getattr(self._fast_impl, "num_v_heads", n_heads))
            self.write_head_dim = int(getattr(self._fast_impl, "head_v_dim", head_dim))
            self._validate_write_gate_groups()
            self._install_fast_projection_factoring()
            self._install_fast_write_gate_constraint()
        except Exception as exc:
            if require_fast:
                raise RuntimeError(
                    "MESH_REQUIRE_FAST_GDN2=1 but the NVIDIA GDN2/FLA backend "
                    "could not be imported. Install NVlabs/GatedDeltaNet-2 and "
                    "flash-linear-attention on the training node."
                ) from exc
            # The fused NVIDIA/FLA stack is optional in local dev and installed
            # on training boxes.  Fall back to the reference scan so model
            # construction and CPU smoke tests remain possible. beta_max is
            # applied in _project. The scan has no softplus, so a nonzero
            # floor would silently disagree with the sealed config.
            if self.min_decay != KAPPA_GDN2_MIN_DECAY:
                raise RuntimeError(
                    "GDN2 reference backend has no softplus floor and would ignore "
                    f"min_decay={self.min_decay!r}. Nonzero min_decay requires the "
                    "NVIDIA fast path."
                ) from exc
            self._fast_impl = None
        else:
            # The pinned forward re-reads GDN2_BETA_MAX / GDN2_GATE_MIN_DECAY
            # on every call. One pair per process; defaults publish nothing.
            install_pinned_gdn2_limit_env(self.beta_max, self.min_decay)
            if self.onorm_rms_floor > 0:
                self._fast_impl.o_norm = RMSNormSwishGateFloor(
                    self._fast_impl.o_norm, self.onorm_eps, self.onorm_rms_floor)
            return

        self.norm = _RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.decay_proj = nn.Linear(d_model, self.inner_dim, bias=True)
        self.erase_proj = nn.Linear(d_model, self.inner_dim, bias=True)
        self.write_proj = nn.Linear(d_model, self.inner_dim, bias=True)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        nn.init.constant_(self.decay_proj.bias, decay_bias)
        nn.init.constant_(self.erase_proj.bias, erase_bias)
        nn.init.constant_(self.write_proj.bias, write_bias)
        self._validate_write_gate_groups()
        self._install_reference_projection_factoring()

    @staticmethod
    def _parse_factored_projection_families(text: str) -> set[str]:
        raw = (text or "").strip().lower()
        if not raw or raw == "none":
            return set()
        if raw == "all":
            return {"q", "k", "v", "o"}
        if "," in raw:
            items = [part.strip() for part in raw.split(",") if part.strip()]
        else:
            items = list(raw)
        allowed = {"q", "k", "v", "o"}
        families = set(items)
        unknown = families - allowed
        if unknown:
            raise ValueError(f"Unknown GDN2 factored projection families: {sorted(unknown)}")
        return families

    def _maybe_factor_linear(self, module: nn.Linear) -> nn.Module:
        rank = min(self.factored_rank, module.weight.shape[0], module.weight.shape[1])
        return _FactoredLinear(module, rank, residual=self.factored_residual)

    def _install_fast_projection_factoring(self) -> None:
        if not self.factored_projection_families or self._fast_impl is None:
            return
        mapping = {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
            "o": "o_proj",
        }
        for family in sorted(self.factored_projection_families):
            name = mapping[family]
            module = getattr(self._fast_impl, name, None)
            if not isinstance(module, nn.Linear):
                raise RuntimeError(f"Fast GDN2 projection {name} is not an nn.Linear")
            setattr(self._fast_impl, name, self._maybe_factor_linear(module))

    def _install_reference_projection_factoring(self) -> None:
        if not self.factored_projection_families:
            return
        mapping = {
            "q": "q_proj",
            "k": "k_proj",
            "v": "v_proj",
            "o": "out_proj",
        }
        for family in sorted(self.factored_projection_families):
            name = mapping[family]
            module = getattr(self, name)
            if not isinstance(module, nn.Linear):
                raise RuntimeError(f"Reference GDN2 projection {name} is not an nn.Linear")
            setattr(self, name, self._maybe_factor_linear(module))

    def _validate_write_gate_groups(self) -> None:
        groups = self.write_gate_groups
        if groups <= 0:
            return
        if groups > self.write_head_dim:
            raise ValueError(
                f"write_gate_groups={groups} exceeds write_head_dim={self.write_head_dim}"
            )
        if self.write_head_dim % groups != 0:
            raise ValueError(
                "write_gate_groups must divide the GDN2 value head dimension "
                f"({groups} !| {self.write_head_dim})"
            )

    def _group_write_logits(self, logits: torch.Tensor) -> torch.Tensor:
        groups = self.write_gate_groups
        if groups <= 0 or groups == self.write_head_dim:
            return logits
        if logits.shape[-1] == self.write_heads * self.write_head_dim:
            prefix = logits.shape[:-1]
            y = logits.reshape(*prefix, self.write_heads, self.write_head_dim)
            grouped = True
        elif logits.ndim >= 2 and logits.shape[-2:] == (
            self.write_heads,
            self.write_head_dim,
        ):
            y = logits
            grouped = False
        else:
            raise RuntimeError(
                "Cannot apply GDN2 write-gate grouping to tensor with shape "
                f"{tuple(logits.shape)}; expected trailing dim "
                f"{self.write_heads * self.write_head_dim} or trailing shape "
                f"({self.write_heads}, {self.write_head_dim})"
            )
        head_prefix = y.shape[:-2]
        group_size = self.write_head_dim // groups
        y = y.reshape(*y.shape[:-1], groups, group_size).mean(dim=-1, keepdim=True)
        y = y.expand(*y.shape[:-1], group_size).reshape(
            *head_prefix, self.write_heads, self.write_head_dim
        )
        if grouped:
            return y.reshape(*prefix, self.write_heads * self.write_head_dim)
        return y

    def _install_fast_write_gate_constraint(self) -> None:
        if self.write_gate_groups <= 0 or self._fast_impl is None:
            return
        if os.environ.get("GDN2_FUSED_PROJ", "1") == "1":
            raise RuntimeError(
                "GDN2_FUSED_PROJ=1 bypasses w_proj's forward hook, which the "
                "write-gate grouping constraint relies on; disable one of them."
            )
        w_proj = getattr(self._fast_impl, "w_proj", None)
        if w_proj is None:
            raise RuntimeError("Fast GDN2 backend has no w_proj module for write-gate grouping")

        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not torch.is_tensor(output):
                return output
            return self._group_write_logits(output)

        self._write_gate_hook = w_proj.register_forward_hook(hook)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        bsz, seqlen, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        decay = self.decay_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        erase = self.erase_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
        write = self.write_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)

        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        v = v.float()
        decay = torch.sigmoid(decay.float())
        erase = torch.sigmoid(erase.float())
        # Pinned forward scales b only when GDN2_BETA_MAX > 0 (or *2 when
        # allow_neg_eigval). Kappa does neither. 1.0 is that unscaled
        # sigmoid; skip the multiply so the scan stays bitwise identical.
        if self.beta_max != KAPPA_GDN2_BETA_MAX:
            erase = erase * self.beta_max
        write = self._group_write_logits(write)
        write = torch.sigmoid(write.float())
        return q, k, v, decay, erase, write

    @staticmethod
    def _scan_chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        erase: torch.Tensor,
        write: torch.Tensor,
        state: torch.Tensor,
        reset: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outs: list[torch.Tensor] = []
        for t in range(q.shape[1]):
            if reset is not None:
                state = torch.where(reset[:, t, None, None, None], 0.0, state)
            q_t = q[:, t]
            k_t = k[:, t]
            v_t = v[:, t]
            decay_t = decay[:, t]
            erase_t = erase[:, t]
            write_t = write[:, t]

            decayed = state * decay_t.unsqueeze(-1)
            erase_vec = erase_t * k_t
            erased_values = torch.einsum("bhd,bhdv->bhv", erase_vec, decayed)
            state = decayed - k_t.unsqueeze(-1) * erased_values.unsqueeze(-2)
            state = state + k_t.unsqueeze(-1) * (write_t * v_t).unsqueeze(-2)
            outs.append(torch.einsum("bhd,bhdv->bhv", q_t, state))
        return torch.stack(outs, dim=1), state

    def _forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        docs = doc_context.current("gdn2")
        reset = doc_context.reset_mask(docs) if docs is not None else None
        q, k, v, decay, erase, write = self._project(x)
        state = torch.zeros(
            bsz,
            self.n_heads,
            self.head_dim,
            self.head_dim,
            dtype=torch.float32,
            device=x.device,
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, seqlen, self.chunk_size):
            end = min(seqlen, start + self.chunk_size)
            args = (
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                decay[:, start:end],
                erase[:, start:end],
                write[:, start:end],
                state,
            )
            if reset is not None:
                # Bind the tensor into checkpoint inputs: backward may run
                # after the forward's document context has been exited.
                args = (*args, reset[:, start:end])
            if self.training:
                y_chunk, state = checkpoint(
                    self._scan_chunk,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                y_chunk, state = self._scan_chunk(*args)
            chunks.append(y_chunk)

        y = torch.cat(chunks, dim=1)
        # The historical CPU scan has no output norm or output gate/gain.
        # Keep that path verbatim at defaults. Opt-in controls normalize per
        # value head without changing checkpoint keys or the pre-norm.
        if self.onorm_eps != DEFAULT_EPS or self.onorm_rms_floor > 0:
            y = normalize_output(y, self.onorm_eps, self.onorm_rms_floor)
        y = y.reshape(bsz, seqlen, self.inner_dim).to(x.dtype)
        return x + self.out_proj(y)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        del max_seqlen
        if self._fast_impl is not None:
            # Checkpoint recomputation and standalone calls re-enter here
            # without visiting a model entry. Compiled regions are covered
            # by the outer eager guard; their recompute replays traced values.
            if not torch.compiler.is_compiling():
                assert_forward_pinned_limit_strings()
        docs = doc_context.current("gdn2")
        if docs is not None:
            if docs.shape != x.shape[:2] or docs.device != x.device:
                raise RuntimeError("GDN2 doc_start must match the input batch, sequence and device")
            if cu_seqlens is not None:
                raise RuntimeError("GDN2 cannot combine doc_context with cu_seqlens")
            if self._fast_impl is not None:
                metadata = doc_context.gdn2_current()
                if metadata is None:
                    raise RuntimeError('MESH_DOCMASK: fast GDN2 requires staged varlen metadata')
                from mesh.model.gdn2_docmask import install_patches
                if not getattr(self, "_mesh_docmask_patched", False):
                    install_patches()
                    self._mesh_docmask_patched = True
                # Fresh identity defeats FLA tensor_cache. Copies recorded in
                # capture read staged contents on every replay.
                cu_seqlens = metadata.cu_seqlens.clone()
                cu_seqlens._mesh_seq_idx = metadata.seq_idx.clone()
                if metadata.chunk_indices is not None:
                    cu_seqlens._mesh_chunk_indices = metadata.chunk_indices.clone()

        if self._fast_impl is not None:
            token = None
            if self._mesh_force_recompute:
                token = _FORCE_GDN2_RECOMPUTE.set(True)
            try:
                if cu_seqlens is None:
                    y, _, _ = self._fast_impl(self.norm(x), attention_mask=None)
                    return x + y
                bsz, seqlen, dim = x.shape
                flat = x.reshape(1, bsz * seqlen, dim)
                y, _, _ = self._fast_impl(
                    self.norm(flat),
                    attention_mask=None,
                    cu_seqlens=cu_seqlens,
                )
                return x + y.reshape(bsz, seqlen, dim)
            finally:
                if token is not None:
                    _FORCE_GDN2_RECOMPUTE.reset(token)

        if cu_seqlens is None:
            return self._forward_sequence(x)

        # Packed documents should not share recurrent state across boundaries.
        bsz, seqlen, dim = x.shape
        flat = x.reshape(bsz * seqlen, dim)
        pieces: list[torch.Tensor] = []
        starts = cu_seqlens[:-1].detach().cpu().tolist()
        ends = cu_seqlens[1:].detach().cpu().tolist()
        for start, end in zip(starts, ends):
            if end > start:
                pieces.append(self._forward_sequence(flat[start:end].unsqueeze(0)).squeeze(0))
        if not pieces:
            return x
        return torch.cat(pieces, dim=0).reshape(bsz, seqlen, dim)
