"""Independent-document context for lambda A2 (``MESH_DOCMASK=1``).

One fixed-shape, graph-capturable description of the documents in a micro-
batch: ``doc_start`` is a (B, S) int32 device tensor holding, for every token,
the row-relative position where its document starts. Row starts are always
document starts (a row that begins mid-document trains that piece as its own
document). A mixer that honours it never lets token ``q`` see a token ``k`` with
``k < doc_start[q]``:

- attention: key ``k`` visible to query ``q`` iff ``doc_start[q] <= k <= q``
  (and inside the sliding window when set);
- recurrent / conv mixers: the carried state and conv taps are reset at
  tokens where ``doc_start[t] == t``.

The tensor lives in a persistent per-(device, B, S) buffer. The trainer stages
each micro-batch into it (``stage``) BEFORE the forward or the CUDA-graph
replay, and runs the forward inside ``active(buf)``; captured kernels read the
buffer's address, so a replay sees the newly staged documents. Shape never
changes, whatever the number of documents.

Graph-backed EDA also shares one EdaGraphBoundaryPlan per device and shape.
Stage shares the GDN2 document budget and refreshes reset/row-offset buffers
in place. Staging merges excess document boundaries before attention and EDA
consume the shared layout; exact eager overflow remains a safety fallback.
Layers read the staged plan; the trainer drains host counts and the device
backstop at its reporting sync.

Flag off (default): ``current()`` is always None and no layer changes path.

Context and staging buffers are process globals: one training forward per
process at a time is assumed, including its backward or graph replay. The
trainer runs forwards on a single thread; overlapping forwards are unsupported.
"""
from __future__ import annotations

import contextlib
import os
import weakref
from typing import Iterator, Mapping, Optional

import torch

ENV_KEY = "MESH_DOCMASK"
GRAPH_DOC_BUDGET = 64
DEV_COMPONENTS = ("attn", "gdn2", "loss")


def dev_components(env: Mapping[str, str] | None = None) -> dict[str, bool]:
    """DEV ONLY: switches are compile/capture-time constants; restart to change."""
    env = os.environ if env is None else env
    keys = [f"MESH_DOCMASK_DEV_{name.upper()}" for name in DEV_COMPONENTS]
    seal = str(env.get("MESH_LAMBDA_SEAL", "0")).strip().lower()
    if seal not in {"", "0", "false", "no", "off"} and any(k in env for k in keys):
        raise ValueError("MESH_LAMBDA_SEAL refuses MESH_DOCMASK_DEV_* (dev only)")
    result = {}
    for name, key in zip(DEV_COMPONENTS, keys):
        raw = str(env.get(key, "1")).strip()
        if raw not in {"0", "1"}:
            raise ValueError(f"{key}={raw!r}: expected 0/1 (dev only)")
        result[name] = raw == "1"
    return result


def effective_components(env: Mapping[str, str] | None = None) -> dict[str, bool]:
    enabled = docmask_enabled(env)
    return {name: enabled and value for name, value in dev_components(env).items()}


def loss_enabled() -> bool:
    """Explicit docmask label builders retain their contract unless bisecting."""
    return not docmask_enabled() or dev_components()["loss"]

_BUFFERS: dict[tuple[str, int, int, int], torch.Tensor] = {}
_ACTIVE: Optional[torch.Tensor] = None
_GDN2_BUFFERS = {}
_ATTENTION_UPDATES = {}
_EDA_GRAPH_LAYERS = weakref.WeakSet()
_EDA_GRAPH_PLANS = {}
_EDA_HOST_OVERFLOW = 0


def register_eda_graph_layer(layer):
    """Let staging discover explicit graph backends as well as env selection."""
    _EDA_GRAPH_LAYERS.add(layer)


def _eda_stage_backends():
    selected = {os.environ.get('MESH_EDA_KERNEL_BACKEND')}
    selected.update(layer.backend for layer in _EDA_GRAPH_LAYERS)
    return tuple(sorted(selected.intersection({'fla_kda_2t_graph', 'flashqla_eda'})))


def _stage_eda(buf, source):
    backends = _eda_stage_backends()
    if not backends:
        return
    from mesh.participant.backends.spark_native.graph.eda_kernels import prepare_eda_graph_boundaries, stage_eda_graph_boundaries
    global _EDA_HOST_OVERFLOW
    # Host boundary preparation belongs here, never in a layer or graph body.
    cpu = source.detach().to(device='cpu', dtype=torch.int32)
    reset = reset_mask(cpu)
    key = (buf.device.type, int(buf.device.index or 0), *buf.shape)
    plan = _EDA_GRAPH_PLANS.get(key)
    if plan is None:
        plan = prepare_eda_graph_boundaries(*buf.shape, device=buf.device, reset=reset)
        _EDA_GRAPH_PLANS[key] = plan
    else:
        stage_eda_graph_boundaries(plan, reset=reset)
    if 'flashqla_eda' in backends:
        from mesh.participant.backends.spark_native.graph.eda_kernels import stage_eda_flashqla_metadata
        stage_eda_flashqla_metadata(plan)
    buf._mesh_eda_graph = plan
    _EDA_HOST_OVERFLOW += int(plan.overflow)


def eda_graph_current():
    """Read staged storage only; safe inside capture."""
    plan = getattr(_ACTIVE, '_mesh_eda_graph', None)
    if _ACTIVE is not None and plan is None:
        raise RuntimeError('EDA graph doc context requires doc_context.stage before forward/capture')
    return plan


def read_and_clear_eda_overflow():
    """Count eager overflow microbatches plus non-fatal device backstops."""
    global _EDA_HOST_OVERFLOW
    count = _EDA_HOST_OVERFLOW
    _EDA_HOST_OVERFLOW = 0
    return count + sum(plan.read_and_clear_overflow() for plan in _EDA_GRAPH_PLANS.values())


def register_attention_update(buf, key, update):
    """Register a fixed-storage mask once; staging refreshes all its windows."""
    _ATTENTION_UPDATES.setdefault(id(buf), {})[key] = update


def _update_attention(buf):
    for update in _ATTENTION_UPDATES.get(id(buf), {}).values():
        update()


def docmask_enabled(env: Mapping[str, str] | None = None) -> bool:
    """``MESH_DOCMASK=1`` turns independent-document semantics on. Default OFF."""
    env = os.environ if env is None else env
    dev_components(env)  # Reject dev controls under a seal even with docmask off.
    raw = str(env.get(ENV_KEY, "") or "").strip().lower()
    if raw in {"", "0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    raise ValueError(f"{ENV_KEY}={raw!r}: expected 0/1")


def buffer_for(device: torch.device | str, batch: int, seq_len: int) -> torch.Tensor:
    """The persistent (batch, seq_len) int32 doc_start buffer for ``device``."""
    device = torch.device(device)
    key = (device.type, int(device.index or 0), int(batch), int(seq_len))
    buf = _BUFFERS.get(key)
    if buf is None:
        buf = torch.zeros((int(batch), int(seq_len)), dtype=torch.int32, device=device)
        _BUFFERS[key] = buf
    return buf


def _cap_graph_documents(doc_start: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Keep the first document starts, merging each excess tail into one doc.

    The graph budget is shared across rows. Reserve one segment for every
    later row so merging never removes a row start. Return the original
    layout when it fits, and count rows whose boundaries were merged.
    """
    cpu = doc_start.detach().to(device='cpu', dtype=torch.int32)
    starts = reset_mask(cpu)
    cap = gdn2_max_docs()
    if int(starts.sum()) <= cap or cpu.shape[0] > cap:
        # More rows than slots cannot fit without crossing row boundaries;
        # retain the existing eager overflow safety for that configuration.
        return doc_start, 0
    capped = cpu.clone()
    remaining, merged = cap, 0
    for row in range(cpu.shape[0]):
        boundaries = torch.nonzero(starts[row]).flatten().tolist()
        keep = min(len(boundaries), remaining - (cpu.shape[0] - row - 1))
        if keep < len(boundaries):
            capped[row, boundaries[keep - 1]:] = boundaries[keep - 1]
            merged += 1
        remaining -= keep
    return capped, merged


def stage(doc_start: torch.Tensor, *, device: torch.device | str | None = None,
          non_blocking: bool = True, gdn2=None) -> torch.Tensor:
    """Copy documents before capture/replay; dispatcher in-place edits restage.

    Storage/.data writes or graph writes into this buffer are unsupported;
    callers must pass a fresh source tensor for such externally written layouts.
    """
    if doc_start.dim() != 2:
        raise ValueError(f"doc_start must be (B, S), got {tuple(doc_start.shape)}")
    dev = torch.device(device) if device is not None else doc_start.device
    buf = buffer_for(dev, doc_start.shape[0], doc_start.shape[1])
    # The trainer passes its already-staged buffer into _CapturedMicrobatch.
    # Avoid rebuilding native metadata on that second staging call. An in-place
    # layout mutation increments _version and still triggers a real refresh.
    if (doc_start is buf and gdn2 is None and non_blocking
            and getattr(buf, '_mesh_stage_version', None) == buf._version
            and getattr(buf, '_mesh_stage_backends', None) == _eda_stage_backends()
            and getattr(buf, '_mesh_stage_gdn2', None) is getattr(buf, '_mesh_gdn2', None)):
        return buf
    merged = 0
    if _eda_stage_backends():
        doc_start, merged = _cap_graph_documents(doc_start)
    buf._mesh_docmask_overflow_merged = merged
    _stage_eda(buf, doc_start)
    # A mutated persistent buffer's attached metadata describes its old layout.
    metadata = gdn2 if gdn2 is not None else (None if doc_start is buf
                                            else getattr(doc_start, '_mesh_gdn2', None))
    if merged:
        # Supplied data-path metadata still describes the uncapped layout.
        metadata = None
    if metadata is None:
        # Compatibility/calibration fallback, outside capture only.
        cpu = doc_start.detach().cpu()
        positions = torch.arange(cpu.shape[1], dtype=torch.int32)
        bounds = torch.nonzero((cpu == positions).flatten()).flatten().tolist()
        metadata = gdn2_metadata(bounds + [cpu.numel()])
    if getattr(getattr(buf, '_mesh_eda_graph', None), 'overflow', False):
        metadata = metadata._replace(overflow=True, chunk_indices=None)
    if metadata.overflow:
        staged = GDN2Metadata(metadata.cu_seqlens.to(dev), None,
                             metadata.seq_idx.to(dev), True)
    else:
        key = (str(dev), *doc_start.shape, metadata.cu_seqlens.numel())
        staged = _GDN2_BUFFERS.get(key)
        if staged is None:
            staged = GDN2Metadata(torch.empty_like(metadata.cu_seqlens, device=dev),
                torch.empty_like(metadata.chunk_indices, device=dev),
                torch.empty_like(metadata.seq_idx, device=dev), False)
            _GDN2_BUFFERS[key] = staged
        for dest, source in zip(staged[:3], metadata[:3]):
            dest.copy_(source, non_blocking=non_blocking)
    buf._mesh_gdn2 = staged
    buf.copy_(doc_start.to(dtype=torch.int32), non_blocking=non_blocking)
    _update_attention(buf)
    buf._mesh_stage_version = buf._version
    buf._mesh_stage_backends = _eda_stage_backends()
    buf._mesh_stage_gdn2 = buf._mesh_gdn2
    return buf


def current(component: str | None = None) -> Optional[torch.Tensor]:
    """The active doc_start buffer, or None (flag off / outside a forward)."""
    if component is not None and docmask_enabled() and not dev_components()[component]:
        return None
    return _ACTIVE


@contextlib.contextmanager
def active(buf: Optional[torch.Tensor]) -> Iterator[Optional[torch.Tensor]]:
    """Make ``buf`` the active doc_start for the enclosed forward (None = off)."""
    global _ACTIVE
    prev = _ACTIVE
    # Persistent buffers were refreshed by stage. Direct/calibration callers
    # may instead mutate an unstaged tensor between contexts. Refresh once,
    # before any layer saves the shared mask for backward.
    if buf is not None and buf is not prev and not any(buf is b for b in _BUFFERS.values()):
        _stage_eda(buf, buf)
        _update_attention(buf)
    _ACTIVE = buf
    try:
        yield buf
    finally:
        _ACTIVE = prev


def doc_start_from_cu_seqlens(cu_seqlens: torch.Tensor | list[int], *, batch: int,
                              seq_len: int) -> torch.Tensor:
    """(B, S) int32 doc_start from flattened row-major cu_seqlens (CPU helper
    for tests and the data path). Every row start must be a boundary."""
    bounds = [int(v) for v in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    total = int(batch) * int(seq_len)
    if not bounds or bounds[0] != 0 or bounds[-1] != total:
        raise ValueError("cu_seqlens must span [0, batch*seq_len]")
    out = torch.empty(total, dtype=torch.int32)
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            raise ValueError("cu_seqlens must be strictly increasing")
        if a // seq_len != (b - 1) // seq_len:
            raise ValueError("a document may not straddle rows")
        out[a:b] = a % seq_len
    return out.view(int(batch), int(seq_len))


def reset_mask(doc_start: torch.Tensor) -> torch.Tensor:
    """(B, S) bool: True at tokens that start a document."""
    pos = torch.arange(doc_start.shape[-1], device=doc_start.device, dtype=doc_start.dtype)
    return doc_start == pos


from typing import NamedTuple


class GDN2Metadata(NamedTuple):
    cu_seqlens: torch.Tensor
    chunk_indices: Optional[torch.Tensor]
    seq_idx: torch.Tensor
    overflow: bool


def gdn2_max_docs(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    cap = int(env.get('MESH_DOCMASK_GDN2_MAX_DOCS', GRAPH_DOC_BUDGET))
    if cap < 1:
        raise ValueError('MESH_DOCMASK_GDN2_MAX_DOCS must be positive')
    return cap


def gdn2_metadata(bounds: list[int], *, max_docs: int | None = None) -> GDN2Metadata:
    """CPU chunk-64 metadata; searchsorted/clamp worklist padding convention."""
    cap = gdn2_max_docs() if max_docs is None else int(max_docs)
    if cap < 1 or len(bounds) < 2 or bounds[0] != 0 or any(b <= a for a,b in zip(bounds,bounds[1:])):
        raise ValueError('invalid GDN2 document boundaries or capacity')
    total, count = bounds[-1], len(bounds)-1
    seq = torch.empty((1,total), dtype=torch.int32)
    chunks = []
    for n,(a,b) in enumerate(zip(bounds,bounds[1:])):
        seq[:,a:b] = n
        chunks.extend((n,i) for i in range((b-a+63)//64))
    if count > cap:
        return GDN2Metadata(torch.tensor(bounds, dtype=torch.int32), None, seq, True)
    nt = (total+63)//64 + cap
    last_chunks = (bounds[-1]-bounds[-2]+63)//64 if count == cap else 0
    start = len(chunks)-last_chunks
    chunks.extend((cap-1, j-start) for j in range(len(chunks),nt))
    return GDN2Metadata(torch.tensor(bounds+[total]*(cap-count), dtype=torch.int32),
                         torch.tensor(chunks, dtype=torch.int32), seq, False)


def gdn2_current() -> Optional[GDN2Metadata]:
    return getattr(_ACTIVE, '_mesh_gdn2', None)
