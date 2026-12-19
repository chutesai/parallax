"""Lambda EDA: math/init copied from the pinned proxy (contract v2).

Proxy eda_mixer.py md5: 0c76d560e71fa222c3a8919674c83089.
Only decay_proj -> f_proj and gamma_proj -> c_proj are renamed. The mesh
pre-norm/residual wrapper uses the proxy RMSNorm math verbatim for parity.
The paper leaves dense H*16 bottlenecks, biased sigmoid gates, short convs,
SiLU output gating and dk**-0.5 readout scaling unspecified; these are binding
proxy conventions. Gate epsilon is sealed at 0.0, never read from the env.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from mesh.model import doc_context
from mesh.model.norm_gain import norm_gain_dtype


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=norm_gain_dtype()))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)


def eda_safe_gate(a, dt_bias, A_log, ell=-5.0, *, gate_eps=0.0):
    """Proxy Eq.15 operation order, canonical [B,T,H,D] inputs only.

    Lambda seals gate_eps=0.0; no ambient GDN2_GATE_MIN_DECAY read.
    """
    if ell != -5.0 or gate_eps != 0.0:
        raise ValueError("lambda EDA requires ell=-5 and gate_eps=0")
    a = a.float()
    H, K = a.shape[-2:]
    u = a + dt_bias.float().reshape(H, K)
    A = A_log.float().exp().reshape(H, 1)
    exponent = -(A / abs(ell)) * F.softplus(u)
    return ell + (-ell) * torch.exp(exponent)


class _CausalConv(nn.Conv1d):
    def __init__(self, channels):
        super().__init__(channels, channels, 4, groups=channels, bias=False)

    def forward(self, x, doc_start=None):
        if doc_start is None:
            y = super().forward(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2)
        else:
            # Fixed-shape taps: no data-dependent host work, including replay.
            T = x.shape[1]
            positions = torch.arange(T, device=x.device)
            padded = F.pad(x, (0, 0, 3, 0))
            y = torch.zeros_like(x)
            for tap in range(4):
                valid = (positions - (3 - tap))[None, :] >= doc_start
                y = y + padded[:, tap:tap + T] * valid[..., None] * self.weight[:, 0, tap]
        return F.silu(y)


class _OutputNorm(_RMSNorm):
    def forward(self, x, gate):
        # Proxy _SiluRMSNorm: division by sqrt, per head, in fp32.
        xf = x.float()
        r = xf.square().mean(-1, keepdim=True).add(self.eps).sqrt()
        return (xf / r * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class _EDAMixer(nn.Module):
    def __init__(self, d_model, n_heads, head_dim, erase_rank, decay_rank, onorm_eps):
        super().__init__()
        C = n_heads * head_dim
        # Construction AND module traversal order match the proxy's RNG draws.
        self.q_proj = nn.Linear(d_model, C, bias=False)
        self.k_proj = nn.Linear(d_model, C, bias=False)
        self.v_proj = nn.Linear(d_model, C, bias=False)
        self.e_proj = nn.Sequential(nn.Linear(d_model, n_heads * erase_rank, bias=False),
                                    nn.Linear(n_heads * erase_rank, C, bias=False))
        self.f_proj = nn.Sequential(nn.Linear(d_model, n_heads * decay_rank, bias=False),
                                    nn.Linear(n_heads * decay_rank, C, bias=False))
        self.c_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        self.A_log = nn.Parameter(torch.empty(n_heads, dtype=torch.float32).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(C) * (math.log(.1) - math.log(.001)) + math.log(.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log._no_weight_decay = self.dt_bias._no_weight_decay = True
        self.q_conv1d, self.k_conv1d, self.v_conv1d = _CausalConv(C), _CausalConv(C), _CausalConv(C)
        self.g_proj = nn.Sequential(nn.Linear(d_model, head_dim, bias=False),
                                    nn.Linear(head_dim, C, bias=True))
        self.o_norm = _OutputNorm(head_dim, onorm_eps)
        self.o_proj = nn.Linear(C, d_model, bias=False)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.constant_(self.c_proj.bias, -2.)


class EDALayer(nn.Module):
    def __init__(self, d_model, n_heads, head_dim, *, chunk_size=64,
                 erase_rank=16, decay_rank=None, gate_lower=-5.0,
                 onorm_eps=1e-6, scale_mode="dk^-0.5", backend="auto"):
        super().__init__()
        decay_rank = 16 if decay_rank is None else decay_rank
        if min(d_model, n_heads, head_dim, erase_rank, decay_rank, chunk_size) <= 0:
            raise ValueError("EDA dimensions and ranks must be positive")
        if erase_rank != 16 or decay_rank != 16 or gate_lower != -5.0 or scale_mode != "dk^-0.5":
            raise ValueError("EDA requires erase/decay_rank=16, gate_lower=-5, scale_mode=dk^-0.5")
        if onorm_eps != 1e-6:
            raise ValueError("EDA requires proxy onorm_eps=1e-6")
        if chunk_size not in (32, 64):
            raise ValueError("KDA chunk_size must be 32 or 64")
        self.n_heads, self.head_dim = n_heads, head_dim
        self.chunk_size, self.backend = chunk_size, backend
        if backend in ('fla_kda_2t_graph', 'flashqla_eda'):
            doc_context.register_eda_graph_layer(self)
        self.scale = head_dim ** -.5  # proxy scale; paper Eq.22 unspecified.
        self.norm = _RMSNorm(d_model)
        self._fast_impl = _EDAMixer(d_model, n_heads, head_dim, erase_rank, decay_rank, onorm_eps)

    def forward(self, x, *, cu_seqlens=None, max_seqlen=None):
        from mesh.model.eda_kernels import eda_recurrence
        from mesh.model.eda_docmask import build_resets
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        m = self._fast_impl
        h = self.norm(x)
        # Current doc_context API has no component argument; GDN2 uses current().
        docs = doc_context.current()
        if docs is not None and (docs.shape != x.shape[:2] or docs.device != x.device):
            raise RuntimeError("EDA doc_start must match the input batch, sequence and device")
        if docs is not None and cu_seqlens is not None:
            raise RuntimeError("EDA cannot combine doc_context and cu_seqlens")
        if cu_seqlens is not None:
            if B != 1:
                raise ValueError("packed EDA expects batch size 1")
            positions = torch.arange(T, device=x.device)
            starts = cu_seqlens[:-1].to(device=x.device)
            docs = torch.where(positions[None, :] >= starts[:, None], starts[:, None], 0).amax(0)[None, :]
        plan = (doc_context.eda_graph_current()
                if docs is not None and self.backend in ('fla_kda_2t_graph', 'flashqla_eda')
                and cu_seqlens is None else None)
        reset = build_resets(docs, T) if docs is not None and plan is None else None
        q, k, v = [conv(proj(h), docs).reshape(B, T, H, D) for proj, conv in
                   ((m.q_proj, m.q_conv1d), (m.k_proj, m.k_conv1d), (m.v_proj, m.v_conv1d))]
        q, k, e = [F.normalize(z.float(), dim=-1) for z in
                   (q, k, m.e_proj(h).reshape(B, T, H, D))]
        log_decay = eda_safe_gate(m.f_proj(h).reshape(B, T, H, D),
                                  m.dt_bias.view(H, D), m.A_log,
                                  ell=-5.0, gate_eps=0.0)
        beta, gamma = m.b_proj(h).float().sigmoid(), m.c_proj(h).float().sigmoid()
        if x.is_cuda and self.backend != "naive_fp32":
            q, k, e = q.to(v.dtype), k.to(v.dtype), e.to(v.dtype)
        o, _ = eda_recurrence(q, k, v, e, log_decay, beta, gamma,
                              cu_seqlens=plan, reset=reset, scale=self.scale, backend=self.backend)
        o = m.o_norm(o.to(v.dtype), m.g_proj(h).reshape(B, T, H, D))
        return x + m.o_proj(o.reshape(B, T, H * D))
