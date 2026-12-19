"""Gated DeltaNet-2 style recurrent mixer.

This is a conservative PyTorch reference implementation intended for model
experiments and DDP baselines.  Production throughput should use a fused scan
kernel, but the parameterization matches the GDN2 update closely enough to
evaluate architecture quality without carrying the Mamba-3 sync path.
"""

from __future__ import annotations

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


class _RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps).to(x.dtype)
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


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
                norm_eps=1e-6,
            )
            self.write_heads = int(getattr(self._fast_impl, "num_v_heads", n_heads))
            self.write_head_dim = int(getattr(self._fast_impl, "head_v_dim", head_dim))
            self._validate_write_gate_groups()
            self._install_fast_projection_factoring()
            self._install_fast_write_gate_constraint()
            return
        except Exception as exc:
            if require_fast:
                raise RuntimeError(
                    "MESH_REQUIRE_FAST_GDN2=1 but the NVIDIA GDN2/FLA backend "
                    "could not be imported. Install NVlabs/GatedDeltaNet-2 and "
                    "flash-linear-attention on the training node."
                ) from exc
            # The fused NVIDIA/FLA stack is optional in local dev and installed
            # on training boxes.  Fall back to the reference scan so model
            # construction and CPU smoke tests remain possible.
            self._fast_impl = None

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outs: list[torch.Tensor] = []
        for t in range(q.shape[1]):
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

    def _forward_sequence(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if x.is_cuda and getattr(self, "_mesh_use_fla_chunk_gdn2", False):
            from fla.ops.gdn2 import chunk_gdn2

            h = self.norm(x)
            q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            k = self.k_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            v = self.v_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            decay_logits = self.decay_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            erase_logits = self.erase_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            write_logits = self._group_write_logits(
                self.write_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim)
            )
            q = F.normalize(q.float(), dim=-1).to(torch.bfloat16)
            k = F.normalize(k.float(), dim=-1).to(torch.bfloat16)
            v = v.to(torch.bfloat16)
            log_decay = F.logsigmoid(decay_logits.float())
            erase = torch.sigmoid(erase_logits.float()).to(torch.bfloat16)
            write = torch.sigmoid(write_logits.float()).to(torch.bfloat16)
            y, _ = chunk_gdn2(
                q, k, v, log_decay, erase, write,
                scale=1.0, cu_seqlens=cu_seqlens,
                disable_recompute=not self._mesh_force_recompute,
            )
            branch = self.out_proj(y.reshape(bsz, seqlen, self.inner_dim).to(x.dtype))
            return branch if getattr(self, "_spark_return_delta", False) else x + branch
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

        y = torch.cat(chunks, dim=1).reshape(bsz, seqlen, self.inner_dim).to(x.dtype)
        branch = self.out_proj(y)
        return branch if getattr(self, "_spark_return_delta", False) else x + branch

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
    ) -> torch.Tensor:
        del max_seqlen
        if cu_seqlens is None and getattr(self, "_mesh_use_ambient_doc_context", False):
            from mesh.backends.spark_gb10.graph import doc_context
            docs = doc_context.current()
            if docs is not None and getattr(docs, "_mesh_eda_eager", None) is not None:
                cu_seqlens = getattr(docs._mesh_eda_eager, "cu_seqlens", None)
        if self._fast_impl is not None:
            token = None
            if self._mesh_force_recompute:
                token = _FORCE_GDN2_RECOMPUTE.set(True)
            try:
                if cu_seqlens is None:
                    y, _, _ = self._fast_impl(self.norm(x), attention_mask=None)
                    return y if getattr(self, "_spark_return_delta", False) else x + y
                bsz, seqlen, dim = x.shape
                flat = x.reshape(1, bsz * seqlen, dim)
                y, _, _ = self._fast_impl(
                    self.norm(flat),
                    attention_mask=None,
                    cu_seqlens=cu_seqlens,
                )
                y = y.reshape(bsz, seqlen, dim)
                return y if getattr(self, "_spark_return_delta", False) else x + y
            finally:
                if token is not None:
                    _FORCE_GDN2_RECOMPUTE.reset(token)

        if cu_seqlens is None:
            return self._forward_sequence(x)

        if x.is_cuda and getattr(self, "_mesh_use_fla_chunk_gdn2", False):
            bsz, seqlen, dim = x.shape
            flat = x.reshape(1, bsz * seqlen, dim)
            out = self._forward_sequence(flat, cu_seqlens=cu_seqlens)
            return out.reshape(bsz, seqlen, dim)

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
            return x * 0 if getattr(self, "_spark_return_delta", False) else x
        return torch.cat(pieces, dim=0).reshape(bsz, seqlen, dim)
