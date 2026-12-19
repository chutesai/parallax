"""Paper Eq. 8/17 EDA adapters; no imports of optional kernels until dispatch.

FLA APIs target dense fla 0.5.2 and graph-capable commit
2d5b8ba6fb8ef10d06589e70ef0e770fd46ea91c, inspected at dispatch. Dense calls have no boundary preparation or host
sync; warm up forward AND backward before CUDA graph capture.

Stage reset/packed metadata once per microbatch with prepare_eda_boundaries,
alongside doc_context staging and BEFORE capture. It copies the completed
boundary tensor to CPU (one blocking device->host transfer for CUDA inputs).
FLA uses those host counts in prepare_chunk_indices, avoiding its CUDA
repeat_interleave host sync. Reset/packed FLA calls still FAIL CLOSED during
capture: 0.5.2 exposes no graph worklist API for changing document boundaries.
Lambda launches with docmask ON and pinned fla_kda_2t_graph.
Stage fixed-capacity raw boundary buffers before capture and every replay.
Native FlashQLA uses int32 device offsets. Trainer staging refreshes one
persistent native worklist before replay; raw calls rebuild it inside capture.
"""
from dataclasses import dataclass
from functools import lru_cache
import importlib
import inspect
import os

from mesh.runtime.lambda_seal import lambda_seal_active

import torch
from torch import Tensor


@dataclass(frozen=True)
class EdaBoundaryPlan:
    """Staged metadata for accelerated eager reset/packed calls.

    Device offsets use original-token units, padded to fixed capacity.
    initial_indices/final_indices and keep_initial map original sequence states.
    original_cu_seqlens preserves empty-sequence final states.
    kda_cu_seqlens_cpu holds doubled offsets on CPU, prepared once at staging.
    All other tensors live on the input device. Treat the plan as immutable;
    prepare a new plan when the microbatch's document boundaries change.
    A plan does not authorize FLA varlen calls inside CUDA graph capture.
    """
    cu_seqlens: Tensor
    initial_indices: Tensor
    final_indices: Tensor
    keep_initial: Tensor
    original_cu_seqlens: Tensor | None = None
    kda_cu_seqlens_cpu: Tensor | None = None


@dataclass
class EdaGraphBoundaryPlan:
    """Persistent graph buffers sharing the GDN2 host document budget.

    Host overflow stages exact dynamic eager boundaries instead of rejecting
    the microbatch. The device counter is a non-fatal backstop, unreachable
    when the trainer routes host overflow eagerly. If staging is bypassed,
    the device path merges the tail to preserve token coverage and counts it.
    Original packed slot count must remain fixed across replays.
    """
    batch: int
    length: int
    max_num_seqs: int
    reset: Tensor
    original_cu_seqlens: Tensor
    overflow_count: Tensor
    overflow: bool = False
    eager_plan: EdaBoundaryPlan | None = None
    flashqla_plan: EdaBoundaryPlan | None = None
    flashqla_meta: object | None = None
    flashqla_eager_plan: EdaBoundaryPlan | None = None
    flashqla_eager_meta: object | None = None

    def read_and_clear_overflow(self):
        """Host-only, non-fatal read at an existing sync, including sealed mode."""
        _refuse_boundary_capture(self.reset.device)
        count = int(self.overflow_count.item())
        self.overflow_count.zero_()
        return count



# Single source of truth for selectable backends; MeshModelConfig validates against it.
EDA_KERNEL_BACKENDS = ('auto', 'naive_fp32', 'fla_kda_2t', 'fla_kda_2t_graph', 'flashqla_eda')


def resolve_eda_backend(backend, device):
    """Port bootstrap choice; never retry a failed CUDA kernel via a fallback."""
    if backend not in EDA_KERNEL_BACKENDS:
        raise ValueError(f'Unknown EDA backend: {backend}')
    if backend == 'auto':
        return 'naive_fp32' if torch.device(device).type == 'cpu' else 'fla_kda_2t'
    return backend

def stage_eda_graph_boundaries(plan, *, reset=None, cu_seqlens=None):
    """Stage before capture/replay; overflow gets exact eager boundaries."""
    _refuse_boundary_capture(plan.reset.device)
    B, T = plan.batch, plan.length
    r = torch.zeros(B, T, dtype=torch.bool) if reset is None else reset.detach().to('cpu')
    if r.shape != (B, T) or r.dtype != torch.bool:
        raise ValueError('reset must be bool [B,T]')
    c = torch.arange(B + 1) * T if cu_seqlens is None else cu_seqlens.detach().to(device='cpu', dtype=torch.long)
    if (c.ndim != 1 or c.numel() != plan.original_cu_seqlens.numel() or
            c[0] != 0 or c[-1] != B*T or (c[1:] < c[:-1]).any()):
        raise ValueError('packed offsets must have fixed slot count, be nondecreasing and span [0,B*T]')
    starts = r.flatten().clone()
    starts[c[:-1][c[:-1] < B*T]] = True
    count = int(starts.sum())
    from mesh.participant.backends.spark_native.graph.doc_context import gdn2_max_docs
    overflow = count > min(plan.max_num_seqs, gdn2_max_docs())
    eager = None
    if overflow:
        # Build once on CPU, then move the full dynamic plan to the device.
        raw = prepare_eda_boundaries(1, B*T, device='cpu', reset=r.reshape(1, -1), cu_seqlens=c)
        bounds = torch.unique_consecutive(raw.cu_seqlens)
        eager = EdaBoundaryPlan(bounds.to(plan.reset.device),
            raw.initial_indices.to(plan.reset.device), raw.final_indices.to(plan.reset.device),
            raw.keep_initial.to(plan.reset.device), raw.original_cu_seqlens.to(plan.reset.device),
            bounds * 2)
    plan.overflow = overflow
    plan.eager_plan = eager
    plan.reset.copy_(r)
    plan.original_cu_seqlens.copy_(c)
    return plan


def prepare_eda_graph_boundaries(batch, length, *, device, reset=None,
                                 cu_seqlens=None, min_doc_length=128):
    """Allocate once; stage_eda_graph_boundaries refreshes each microbatch."""
    _refuse_boundary_capture(device)
    if min(batch, length, min_doc_length) < 1:
        raise ValueError('batch, length and min_doc_length must be positive')
    if cu_seqlens is not None and batch != 1:
        raise ValueError('cu_seqlens requires B=1')
    from mesh.participant.backends.spark_native.graph.doc_context import gdn2_max_docs
    capacity = max(gdn2_max_docs(), batch * ((length + min_doc_length - 1) // min_doc_length))
    n = batch + 1 if cu_seqlens is None else cu_seqlens.numel()
    plan = EdaGraphBoundaryPlan(batch, length, capacity,
        torch.empty(batch, length, device=device, dtype=torch.bool),
        torch.empty(n, device=device, dtype=torch.long),
        torch.zeros((), device=device, dtype=torch.long))
    return stage_eda_graph_boundaries(plan, reset=reset, cu_seqlens=cu_seqlens)


def _graph_device_boundaries(staged):
    plan = _prepare_device_boundaries(1, staged.batch * staged.length,
        device=staged.reset.device, cu_seqlens=staged.original_cu_seqlens,
        reset=staged.reset.reshape(1, -1))
    total = staged.batch * staged.length
    count = (plan.cu_seqlens[:-1] < total).sum()
    # Fixed shapes and device-only ops: record overflow without poisoning CUDA
    # with an async assert, and preserve EOS even when staging was bypassed.
    capacity = staged.max_num_seqs
    staged.overflow_count.add_((count > capacity).to(dtype=torch.long))
    padded = torch.cat((plan.cu_seqlens, plan.cu_seqlens.new_full((capacity,), total)))
    boundaries = torch.cat((padded[:capacity],
                            plan.cu_seqlens.new_full((1,), total)))
    return EdaBoundaryPlan(boundaries,
        plan.initial_indices.clamp_max(capacity - 1),
        plan.final_indices.clamp_max(capacity - 1),
        plan.keep_initial & (plan.initial_indices < capacity), plan.original_cu_seqlens)


def stage_eda_flashqla_metadata(staged):
    """Refresh all native fields before replay; validate before any copy."""
    _refuse_boundary_capture(staged.reset.device)
    module = _flashqla_module()
    if staged.overflow:
        raw = staged.eager_plan
        if raw is None:
            raise RuntimeError('native overflow requires an exact eager boundary plan')
        fresh = EdaBoundaryPlan(raw.cu_seqlens.to(torch.int32),
            raw.initial_indices, raw.final_indices, raw.keep_initial, raw.original_cu_seqlens)
        meta = module.prepare_eda_metadata(fresh.cu_seqlens, staged.batch * staged.length)
        staged.flashqla_eager_plan, staged.flashqla_eager_meta = fresh, meta
        return
    fresh = _graph_device_boundaries(staged)
    fresh = EdaBoundaryPlan(fresh.cu_seqlens.to(torch.int32),
        fresh.initial_indices, fresh.final_indices, fresh.keep_initial,
        fresh.original_cu_seqlens)
    # Build from fresh offsets first: a malformed new worklist must not modify
    # even one field of the persistent plan used by the captured graph.
    meta = module.prepare_eda_metadata(fresh.cu_seqlens, staged.batch * staged.length)
    old_plan, old_meta = staged.flashqla_plan, staged.flashqla_meta
    if (old_plan is None) != (old_meta is None):
        raise RuntimeError('native persistent plan and metadata must be initialized together')
    plan_fields = ('cu_seqlens', 'initial_indices', 'final_indices',
                   'keep_initial', 'original_cu_seqlens')
    meta_fields = ('cu_seqlens', 'chunk_indices', 'chunk_offsets', 'num_chunks')
    if old_plan is not None:
        for old, new, fields in ((old_plan, fresh, plan_fields), (old_meta, meta, meta_fields)):
            for name in fields:
                dest, source = getattr(old, name), getattr(new, name)
                if (dest.shape != source.shape or dest.dtype != source.dtype
                        or dest.device != source.device):
                    raise RuntimeError(f'native staged {name} shape/dtype/device changed')
        for name in plan_fields:
            getattr(old_plan, name).copy_(getattr(fresh, name))
        for name in meta_fields:
            getattr(old_meta, name).copy_(getattr(meta, name))
    else:
        staged.flashqla_plan, staged.flashqla_meta = fresh, meta
    staged.flashqla_eager_plan = staged.flashqla_eager_meta = None


def _prepare_device_boundaries(batch: int, length: int, *, device,
                           cu_seqlens=None, reset=None) -> EdaBoundaryPlan:
    """Device-only construction; staging supplies host metadata separately."""
    total = batch * length
    if cu_seqlens is None:
        original = torch.arange(batch + 1, device=device, dtype=torch.long) * length
    else:
        if batch != 1:
            raise ValueError('cu_seqlens requires B=1')
        original = cu_seqlens.to(device=device, dtype=torch.long)
    n = original.numel() - 1
    if reset is None:
        ids = torch.arange(n, device=device)
        return EdaBoundaryPlan(original, ids, ids, torch.ones(n, device=device, dtype=torch.bool), original)
    if reset.shape != (batch, length) or reset.dtype != torch.bool:
        raise ValueError('reset must be bool [B,T]')
    if total == 0:
        raise ValueError('reset with an empty sequence is unsupported')
    starts = torch.zeros(total + 1, device=device, dtype=torch.bool)
    starts = starts.scatter(0, original, True)
    starts = torch.cat((starts[:-1] | reset.reshape(-1), starts[-1:]))
    pos = torch.arange(total + 1, device=device)
    boundaries = torch.where(starts, pos, total).sort().values
    ranks = starts.long().cumsum(0) - 1
    first = ranks[original[:-1]]
    last = ranks[(original[1:] - 1).clamp_min(0)]
    keep = (original[1:] > original[:-1]) & ~reset.reshape(-1)[original[:-1].clamp_max(total - 1)]
    # Empty original sequences have no tokens; their state is handled separately.
    return EdaBoundaryPlan(boundaries, first, last, keep, original)


def _refuse_boundary_capture(device):
    if torch.device(device).type == 'cuda' and torch.cuda.is_current_stream_capturing():
        raise RuntimeError('fla_kda_2t reset/packed calls are unsupported inside CUDA graph capture; '
                           'stage prepare_eda_boundaries once per microbatch before capture '
                           'and execute document-aware EDA eagerly outside capture')


def prepare_eda_boundaries(batch: int, length: int, *, device,
                           cu_seqlens=None, reset=None) -> EdaBoundaryPlan:
    """Stage once per microbatch, alongside doc_context, before any capture.

    Packed inputs require B=1 and nondecreasing offsets from 0 to length.
    Empty original sequences are supported. Reset uses worst-case B*T capacity.
    After device-only construction, .to('cpu') below is the SINGLE blocking
    device->host transfer/sync for CUDA metadata. Doubling happens on CPU.
    Reusing the returned immutable plan performs no additional boundary sync.
    Raw reset/packed eager calls stage here automatically on each invocation;
    trainers should pass the staged plan to amortize this across layers.
    """
    _refuse_boundary_capture(device)
    plan = _prepare_device_boundaries(batch, length, device=device,
                                      cu_seqlens=cu_seqlens, reset=reset)
    host = plan.cu_seqlens.to(device='cpu') * 2
    return EdaBoundaryPlan(plan.cu_seqlens, plan.initial_indices, plan.final_indices,
                           plan.keep_initial, plan.original_cu_seqlens, host)


_KDA_REQUIRED = frozenset(('q', 'k', 'v', 'g', 'beta', 'scale', 'initial_state',
    'output_final_state', 'use_qk_l2norm_in_kernel', 'use_gate_in_kernel',
    'use_beta_sigmoid_in_kernel', 'safe_gate', 'state_v_first',
    'disable_recompute', 'cu_seqlens', 'cu_seqlens_cpu'))


def _validate_chunk_kda(fn, *, graph=False):
    # **kwargs is not evidence of support: 0.5.2 silently swallows graph kwargs.
    signature = inspect.signature(fn)
    declared = {name for name, p in signature.parameters.items()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY)}
    missing = (_KDA_REQUIRED | ({'use_graph', 'max_num_seqs'} if graph else set())) - declared
    if missing:
        backend = 'fla_kda_2t_graph (2d5b8ba6)' if graph else 'fla_kda_2t'
        raise RuntimeError(backend + ' requires declared chunk_kda parameters: '
                           + ', '.join(sorted(missing)))
    return fn


def build_interleaved_kda_inputs(q, k, v, e, log_decay, beta, gamma):
    """Eq.17 mapping, adapted from experiments/gdn2_sync_20261002/eda_mixer.py."""
    def interleave(even, odd):
        return torch.stack((even, odd), dim=2).flatten(1, 2).contiguous()
    return dict(q=interleave(torch.zeros_like(q), q), k=interleave(e, k),
                v=interleave(torch.zeros_like(v), v),
                g=interleave(log_decay, torch.zeros_like(log_decay)),
                beta=interleave(gamma, beta))


def _load_chunk_kda():
    try:
        return _validate_chunk_kda(importlib.import_module('fla.ops.kda').chunk_kda)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError('fla_kda_2t requires fla==0.5.2 with fla.ops.kda.chunk_kda') from exc


def _load_chunk_kda_graph():
    try:
        return _validate_chunk_kda(importlib.import_module('fla.ops.kda').chunk_kda, graph=True)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError('fla_kda_2t_graph requires fla commit 2d5b8ba6fb8ef10d06589e70ef0e770fd46ea91c') from exc


@lru_cache(maxsize=1)
def _flashqla_module():
    return importlib.import_module('flash_qla')


def _load_chunk_eda():
    try:
        return _flashqla_module().chunk_eda
    except (ImportError, AttributeError) as exc:
        raise RuntimeError('flashqla_eda requires the native flash_qla.chunk_eda extension; it is not installed') from exc


def validate_flashqla_eda_runtime(device):
    """Fail before model construction when the selected native slot is absent."""
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('flashqla_eda startup requires a CUDA SM120 device')
    capability = torch.cuda.get_device_capability(device)
    if capability != (12, 0):
        raise RuntimeError(f'flashqla_eda startup requires SM120; found SM {capability[0]}.{capability[1]}')
    try:
        importlib.import_module('tilelang')
        module = _flashqla_module()
        if not callable(module.chunk_eda) or not callable(module.prepare_eda_metadata):
            raise AttributeError('chunk_eda / prepare_eda_metadata are missing')
        # The explicit native dispatch validates that all SM120 stages exist;
        # it cannot silently choose the reference implementation.
        importlib.import_module('flash_qla.ops.erase_delta_attention.chunk')._backend('tilelang', device)
    except Exception as exc:
        raise RuntimeError(f'flashqla_eda startup requires FlashQLA SM120 stages and tilelang: {exc}') from exc


def _scan(q, k, v, e, g, beta, gamma, state, reset, scale):
    # Adapted from the proxy naive_eda_recurrence, Eq.8, with FP32 accumulation.
    q, k, v, e, g, beta, gamma = [x.float() for x in (q, k, v, e, g, beta, gamma)]
    outputs = []
    for t in range(q.shape[1]):
        if reset is not None:
            state = torch.where(reset[:, t, None, None, None], torch.zeros_like(state), state)
        state = state * g[:, t].exp().unsqueeze(-1)
        read = torch.einsum('bhk,bhkv->bhv', e[:, t], state)
        state = state - gamma[:, t, :, None, None] * e[:, t, :, :, None] * read.unsqueeze(-2)
        residual = v[:, t] - torch.einsum('bhk,bhkv->bhv', k[:, t], state)
        state = state + beta[:, t, :, None, None] * k[:, t, :, :, None] * residual.unsqueeze(-2)
        outputs.append(torch.einsum('bhk,bhkv->bhv', q[:, t] * scale, state))
    return (torch.stack(outputs, dim=1) if outputs else v[:, :0]), state


def eda_recurrence(q, k, v, e, log_decay, beta, gamma, *, cu_seqlens=None,
                   reset=None, initial_state=None, output_final_state=False,
                   scale=None, backend='auto', graph_min_doc_length=128):
    """EDA in [B,T,H,D], K-major FP32 state [N,H,K,V].

    Output dtype follows v; final states are FP32. reset clears before a token,
    including t=0 (therefore discarding that sequence's initial state).
    Packed final states follow the original cu_seqlens, even with extra resets.
    scale=None uses K**-0.5, matching mesh's current GDN2 call convention;
    paper Eq.22 leaves this convention under-specified.

    auto uses naive_fp32 on CPU and the FP32 fla_kda_2t port on CUDA.
    GPU qualification belongs to the autoresearch driver. MESH_LAMBDA_SEAL rejects auto and
    naive_fp32 except explicitly pinned naive_fp32 on CPU with
    MESH_PREFLIGHT_SCRATCH=1. There is no fallback after kernel failure.
    Advanced: cu_seqlens may be an EdaBoundaryPlan for eager backends or an
    EdaGraphBoundaryPlan for either graph-capable backend (reset then must be None).
    Allocate the graph plan once before capture; stage it before each replay.
    Raw graph reset/packed calls stage automatically and are eager-only.
    graph_min_doc_length fixes the capacity budget for that convenience path.
    """
    B, T, H, K = q.shape
    if k.shape != q.shape or e.shape != q.shape or log_decay.shape != q.shape:
        raise ValueError('q/k/e/log_decay must have matching [B,T,H,K] shapes')
    if v.shape[:3] != (B, T, H) or beta.shape != (B, T, H) or gamma.shape != beta.shape:
        raise ValueError('v must have H_qk==H_v; beta/gamma must be [B,T,H]')
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    sealed = lambda_seal_active()
    scratch_cpu = (os.environ.get('MESH_PREFLIGHT_SCRATCH') == '1'
                   and backend == 'naive_fp32'
                   and all(x.device.type == 'cpu' for x in (q, k, v, e, log_decay, beta, gamma)))
    if sealed and backend not in ('fla_kda_2t_graph', 'flashqla_eda') and not scratch_cpu:
        raise RuntimeError('MESH_LAMBDA_SEAL requires an explicitly pinned accelerated EDA backend')
    backend = resolve_eda_backend(backend, q.device)
    if backend not in EDA_KERNEL_BACKENDS or backend == 'auto':
        raise ValueError(f'Unknown EDA backend: {backend}')
    if (backend == 'fla_kda_2t_graph'
            and not isinstance(cu_seqlens, (EdaGraphBoundaryPlan, EdaBoundaryPlan))
            and (reset is not None or cu_seqlens is not None)):
        cu_seqlens = prepare_eda_graph_boundaries(B, T, device=q.device,
            cu_seqlens=cu_seqlens, reset=reset, min_doc_length=graph_min_doc_length)
        reset = None
    graph_staged = cu_seqlens if isinstance(cu_seqlens, EdaGraphBoundaryPlan) else None
    if graph_staged is not None:
        if backend not in ('fla_kda_2t_graph', 'flashqla_eda') or reset is not None:
            raise ValueError('graph plan requires a graph-capable backend and reset=None')
        if (B, T) != (graph_staged.batch, graph_staged.length):
            raise ValueError('graph plan shape mismatch')
        if graph_staged.overflow:
            _refuse_boundary_capture(q.device)
        if backend == 'flashqla_eda':
            plan = (graph_staged.flashqla_eager_plan if graph_staged.overflow
                    else graph_staged.flashqla_plan)
            meta = (graph_staged.flashqla_eager_meta if graph_staged.overflow
                    else graph_staged.flashqla_meta)
            if plan is None or meta is None:
                raise RuntimeError('flashqla_eda graph plan requires staged native plan and metadata')
            if plan.cu_seqlens.dtype != torch.int32 or meta.cu_seqlens.dtype != torch.int32:
                raise RuntimeError('flashqla_eda staged offsets must already be int32')
            if meta.cu_seqlens.data_ptr() != plan.cu_seqlens.data_ptr():
                raise RuntimeError('flashqla_eda metadata must reference the staged offsets')
        elif graph_staged.overflow:
            plan = graph_staged.eager_plan
            backend = 'fla_kda_2t'
        else:
            plan = _graph_device_boundaries(graph_staged)
    else:
        plan = cu_seqlens if isinstance(cu_seqlens, EdaBoundaryPlan) else None
    if backend == 'fla_kda_2t_graph' and plan is not None and graph_staged is None:
        raise ValueError('graph backend requires EdaGraphBoundaryPlan')
    if plan is not None and reset is not None:
        raise ValueError('a precomputed plan already includes reset boundaries')
    if reset is not None and (reset.shape != (B, T) or reset.dtype != torch.bool):
        raise ValueError('reset must be bool [B,T]')
    if plan is None and cu_seqlens is not None and B != 1:
        raise ValueError('cu_seqlens requires B=1')
    N = plan.initial_indices.numel() if plan is not None else (B if cu_seqlens is None else cu_seqlens.numel() - 1)
    if initial_state is not None and initial_state.shape != (N, H, K, V):
        raise ValueError(f'initial_state must be [{N},{H},{K},{V}] K-major')
    if backend == 'naive_fp32':
        if plan is not None:
            raise ValueError('precomputed plans are for accelerated backends; use raw boundaries for naive_fp32')
        state = q.new_zeros(N, H, K, V, dtype=torch.float32) if initial_state is None else initial_state.float()
        if cu_seqlens is None:
            o, final = _scan(q, k, v, e, log_decay, beta, gamma, state, reset, scale)
        else:
            # Reference-only host sync: packed offsets .tolist(), never in fast paths.
            bounds = cu_seqlens.tolist()
            outputs, finals = [], []
            for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                xs = [x[:, a:b] for x in (q, k, v, e, log_decay, beta, gamma)]
                out, st = _scan(*xs, state[i:i+1], None if reset is None else reset[:, a:b], scale)
                outputs.append(out)
                finals.append(st)
            o, final = torch.cat(outputs, dim=1), torch.cat(finals, dim=0)
        return o.to(v.dtype), final if output_final_state else None
    needs_plan = plan is not None or cu_seqlens is not None or reset is not None
    if backend == 'fla_kda_2t' and needs_plan:
        _refuse_boundary_capture(q.device)
    q, k, e = (x.to(v.dtype) for x in (q, k, e))
    fn = (_load_chunk_kda() if backend == 'fla_kda_2t' else
          _load_chunk_kda_graph() if backend == 'fla_kda_2t_graph' else _load_chunk_eda())
    if backend == 'flashqla_eda' and (K != 128 or V != 128 or any(x.dtype != torch.bfloat16 for x in (q, k, v, e))):
        raise ValueError('flashqla_eda v1 requires bf16 q/k/v/e and K=V=128')
    kwargs = dict(scale=scale, initial_state=None if initial_state is None else initial_state.float(), output_final_state=output_final_state,
                  use_qk_l2norm_in_kernel=False)
    original = None
    if needs_plan:
        if plan is None:
            prepare = prepare_eda_boundaries if backend == 'fla_kda_2t' else _prepare_device_boundaries
            plan = prepare(B, T, device=q.device, cu_seqlens=cu_seqlens, reset=reset)
        original = plan.original_cu_seqlens
        capacity = plan.cu_seqlens.numel() - 1
        if initial_state is not None:
            expanded = initial_state.new_zeros(capacity, H, K, V, dtype=torch.float32)
            kwargs['initial_state'] = expanded.index_add(0, plan.initial_indices.clamp_max(capacity - 1),
                                                         initial_state.float() * plan.keep_initial[:, None, None, None])
        xs = [x.reshape(1, B*T, *x.shape[2:]) for x in (q, k, v, e, log_decay, beta, gamma)]
        kwargs['cu_seqlens'] = plan.cu_seqlens
    else:
        xs = (q, k, v, e, log_decay, beta, gamma)
    # [batch180] Uniform docmask segments take FLA's batched path instead of
    # its varlen path: both chunk each sequence from its own start, so when
    # every doubled segment has the same chunk-aligned length and no state
    # crosses the call, the packed [1,total2,...] tensors reshape for free
    # to [nseq,L2,...] and cu_seqlens is dropped. The verdict reads only the
    # staged CPU offsets (no device sync); any non-uniform plan, stateful
    # call, or other backend keeps the varlen code below verbatim.
    batch180 = None
    if (backend == 'fla_kda_2t' and needs_plan and plan is not None
            and initial_state is None and not output_final_state
            and getattr(plan, 'kda_cu_seqlens_cpu', None) is not None
            and plan.kda_cu_seqlens_cpu.device.type == 'cpu'):
        offs = plan.kda_cu_seqlens_cpu
        if offs.numel() >= 3 and int(offs[0]) == 0 and int(offs[-1]) == 2 * B * T:
            diffs = offs[1:] - offs[:-1]
            L2 = int(diffs[0])
            if L2 >= 64 and L2 % 64 == 0 and bool((diffs == L2).all()):
                batch180 = (int(offs.numel()) - 1, L2)
    # [native244] Native non-2T forward with FLA surrogate VJP
    # (eda_native244; probed iters 241-242: 2.55 ms vs FLA 12.81 ms fwd,
    # rel_fwd 7.4e-4 at live geometry). Taken only where the batch180
    # verdict already proved uniform state-free segments (so no initial
    # state and no final state crosses the call). The autograd.Function
    # runs the same graph in the checkpoint first pass and replay --
    # iter243's recompute-guarded branch changed the saved-tensor set
    # between passes and tripped check_recomputed_tensors_match. Its
    # backward re-runs this function with the branch suppressed, so every
    # gradient is the exact FLA gradient below; only the forward values
    # come from the native kernel. Any other shape/backend/stateful call
    # keeps the FLA path verbatim. MESH_EDA_NATIVE244=0 disables.
    if (batch180 is not None and B == 1 and K == V and q.is_cuda
            and v.dtype in (torch.float32, torch.bfloat16)
            and os.environ.get('MESH_EDA_NATIVE244', '1') == '1'):
        from mesh.participant.backends.spark_native.graph.eda_native244 import native244_apply, native244_suppressed
        if not native244_suppressed():
            nseq244, L2_244 = batch180
            doc_len244 = L2_244 // 2
            if doc_len244 * nseq244 == T and doc_len244 % 8 == 0:
                if not globals().get('_NATIVE244_ANNOUNCED'):
                    globals()['_NATIVE244_ANNOUNCED'] = True
                    print(f'[native244] native EDA forward / FLA VJP '
                          f'(nseq={nseq244}, doc_len={doc_len244})', flush=True)
                def _ref244(*xs244):
                    o_ref244, _ = eda_recurrence(
                        *xs244, cu_seqlens=plan, reset=None,
                        initial_state=None, output_final_state=False,
                        scale=scale, backend=backend)
                    return o_ref244
                o244 = native244_apply(
                    *[x.contiguous() for x in xs],
                    scale=scale, doc_len=doc_len244, ref_fn=_ref244)
                return o244.reshape(B, T, H, V).to(v.dtype), None
    if backend in ('fla_kda_2t', 'fla_kda_2t_graph'):
        if backend == 'fla_kda_2t_graph':
            # Pinned ops_kda_chunk.py:70-84,303-327: repeated EOS padding,
            # capacity-shaped h0/dht, no CPU offsets, recomputation required.
            # ops_utils_index.py:186-211 builds sentinel worklists on-device
            # on every call, uncached, so layout changes work during replay.
            kwargs.update(use_graph=True, max_num_seqs=capacity if needs_plan else B,
                          cu_seqlens_cpu=None)
            if needs_plan:
                kwargs['cu_seqlens'] = plan.cu_seqlens * 2
        elif needs_plan:
            if plan.kda_cu_seqlens_cpu is None or plan.kda_cu_seqlens_cpu.device.type != 'cpu':
                raise RuntimeError('FLA boundary plan requires staged kda_cu_seqlens_cpu; '
                                   'call prepare_eda_boundaries before capture')
            if batch180 is None:
                kwargs.update(cu_seqlens=plan.cu_seqlens * 2,
                              cu_seqlens_cpu=plan.kda_cu_seqlens_cpu)
            else:
                kwargs.pop('cu_seqlens', None)
        # fla_kda_2t saves the forward chunk intermediates (w/u/kg/Aqk/Akk/h)
        # instead of recomputing them in backward; under the per-layer
        # activation checkpoint they live only for one layer's replay window.
        # The graph backend requires recomputation (pinned schedule above).
        kwargs.update(use_gate_in_kernel=False, safe_gate=False, state_v_first=False,
                      use_beta_sigmoid_in_kernel=False,
                      disable_recompute=(backend == 'fla_kda_2t'))
        built = build_interleaved_kda_inputs(*xs)
        if batch180 is not None:
            nseq, L2 = batch180
            if not globals().get('_BATCH180_ANNOUNCED'):
                globals()['_BATCH180_ANNOUNCED'] = True
                print(f'[batch180] uniform docmask segments -> batched FLA path '
                      f'(nseq={nseq}, L2={L2})', flush=True)
            built = {name: x.reshape(nseq, L2, *x.shape[2:])
                     for name, x in built.items()}
            o, final = fn(**built, **kwargs)
            o = o.reshape(1, nseq * L2, *o.shape[2:])
        else:
            o, final = fn(**built, **kwargs)
        o = o[:, 1::2]
    elif backend == 'flashqla_eda':
        # Native API requires int32 offsets and must fail if TileLang is absent.
        kwargs['backend'] = 'tilelang'
        if needs_plan:
            kwargs['cu_seqlens'] = (plan.cu_seqlens if graph_staged is not None
                                    or plan.cu_seqlens.dtype == torch.int32
                                    else plan.cu_seqlens.to(torch.int32))
        if graph_staged is not None:
            kwargs['eda_meta'] = meta
        o, final = fn(*xs, **kwargs)
    if needs_plan and output_final_state:
        final = final[plan.final_indices]
        if original is not None:
            empty = original[1:] == original[:-1]
            empty_state = final.new_zeros(final.shape) if initial_state is None else initial_state.float()
            final = torch.where(empty[:, None, None, None], empty_state, final)
    return o.reshape(B, T, H, V).to(v.dtype), final if output_final_state else None
