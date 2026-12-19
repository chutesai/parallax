"""Offloaded ternary expert training (MESH_EXPERT_OFFLOAD=1).

The STE ternary expert path keeps bf16 master Parameters + autograd grads +
Adam state + per-forward quantized weight stacks on the GPU.  At ~5B MoE scale
that is tens of GB.  The production trainer never pays it (packed ternary,
CPU masters) — this module gives the local harnesses the same deal without
changing training semantics beyond the FAA freeze window:

  GPU:  int8 ternary stacks {-1,0,1} + per-expert fp32 alphas, for the local
        expert set (owned subset under surrogates, all experts under DDP).
        Forward and dgrad consume them directly (native grouped-ternary
        kernels on CUDA, exact dequant+bmm everywhere else).
  CPU:  fp32 masters (pinned), fp32 window-accumulation buffers fed by the
        backward's per-expert wgrads (async D2H through pinned staging), and
        the Adam state used by the FAA boundary replay.

At an expert's FAA boundary the harness replays the window-mean grad through
`cpu_adamw_replay` (identical math to the harness _adamw_microstep_param, at
the per-logical-step scheduled LR), requantizes the master to int8+alpha and
uploads ~MBs back into the GPU stacks in-place.

Expert weight Parameters are DE-REGISTERED at install (they no longer appear
in named_parameters), so optimizers and DDP never see them; routing-weight
gradients still flow through the offloaded autograd function.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import contextlib
import math
import os
import time
from dataclasses import dataclass

import torch

from mesh.model import longctx as _longctx
from mesh.model.cpu_adamw_replay import (
    cpp_adamw_replay_,
    fused_adamw_replay_,
    preload_cpp_replay,
)

__all__ = [
    "OffloadedExpertState",
    "PreparedTernaryRows",
    "SharedCutlassFP4Scratch",
    "SharedStagePool",
    "OffloadBoundaryWorker",
    "install_expert_offload",
    "install_exact_ternary_offload",
    "resident_expert_bytes",
    "offloaded_assignments_forward",
    "offloaded_routed_forward",
    "cpu_adamw_replay",
    "requantize_master",
    "apply_expert_update",
    "requantize_and_upload",
    "requantize_masters_batched",
    "apply_expert_updates_batched",
    "batched_padded_wgrads",
    "estimate_host_bytes",
    "resolve_accum_device",
    "measure_offload_bandwidth",
    "replay_pool",
]


from mesh.model.row_scales import broadcast as _row_scale_broadcast


def _ternary_quantize_master(master: torch.Tensor, fmt=None) -> tuple[torch.Tensor, float | torch.Tensor]:
    """absmean ternary quantization — the TernaryLinear/_vectorized_ternary_ste
    convention: alpha = mean(|W|), t = round(W/alpha).clamp(-1, 1).

    ``fmt`` (mesh.model.row_scales.QuantizerFormat) makes the format explicit
    at the call sites that must agree across boxes, relays (genesis recreated
    from the seed) and export hosts; ``None`` reads the sealed env. Under the
    row format: one fp16-canonical scale per output row (a 1-D input is one
    row) and, with ternary_24, the pair projection at that row scale."""
    w = master.float()
    if fmt is None:
        from mesh.model.row_scales import QuantizerFormat
        fmt = QuantizerFormat.sealed()
    if fmt.row_scales:
        rows = w if w.ndim == 2 else w.reshape(1, -1)
        alpha = rows.abs().mean(-1).clamp_min(1e-5).half().float()
        t = (rows / alpha[:, None]).round().clamp(-1, 1).to(torch.int8)
        if fmt.ternary_24:
            from mesh.model.federated_relora import _enforce_ternary_24
            t = _enforce_ternary_24(t, rows, alpha=alpha, pattern=fmt.ternary_24_pattern)
        return t.reshape(w.shape), alpha
    alpha = float(w.abs().mean().clamp(min=1e-5))
    t = torch.round(w / alpha).clamp_(-1, 1).to(torch.int8)
    if fmt.ternary_24 and fmt.ternary_24_pattern != "pair8":
        from mesh.model.federated_relora import _enforce_ternary_24
        t = _enforce_ternary_24(t, w, alpha=alpha, pattern=fmt.ternary_24_pattern)
    return t, alpha


_CUTLASS_STAGED_CACHE_DIRECTIONS = frozenset(
    {
        ("up", False),
        ("gate", False),
        ("down", False),
        ("up", True),
        ("gate", True),
        ("down", True),
    }
)


def _parse_cutlass_staged_cache_policy(
    raw: str,
) -> frozenset[tuple[str, bool]]:
    """Parse an opt-in subset of staged E2M1 projections to retain.

    A bare projection name retains both its forward and transpose encoding.
    Directional names use ``_fwd`` and ``_bwd``. ``forward``, ``backward``,
    and ``all`` are convenient rate-card aliases.
    """

    value = raw.strip().lower()
    if value in {"", "none", "0", "off"}:
        return frozenset()
    aliases: dict[str, frozenset[tuple[str, bool]]] = {
        "all": _CUTLASS_STAGED_CACHE_DIRECTIONS,
        "forward": frozenset(
            {("up", False), ("gate", False), ("down", False)}
        ),
        "backward": frozenset(
            {("up", True), ("gate", True), ("down", True)}
        ),
        "transpose": frozenset(
            {("up", True), ("gate", True), ("down", True)}
        ),
        "up": frozenset({("up", False), ("up", True)}),
        "gate": frozenset({("gate", False), ("gate", True)}),
        "down": frozenset({("down", False), ("down", True)}),
        "up_fwd": frozenset({("up", False)}),
        "gate_fwd": frozenset({("gate", False)}),
        "down_fwd": frozenset({("down", False)}),
        "up_bwd": frozenset({("up", True)}),
        "gate_bwd": frozenset({("gate", True)}),
        "down_bwd": frozenset({("down", True)}),
        "up_t": frozenset({("up", True)}),
        "gate_t": frozenset({("gate", True)}),
        "down_t": frozenset({("down", True)}),
    }
    selected: set[tuple[str, bool]] = set()
    for token in (part.strip() for part in value.split(",")):
        directions = aliases.get(token)
        if directions is None:
            choices = ", ".join(sorted(aliases))
            raise ValueError(
                f"unknown staged CUTLASS cache token {token!r}; expected {choices}"
            )
        selected.update(directions)
    return frozenset(selected)


# Staged E2M1 caches are built one expert bank (one layer) at a time, so a
# per-bank check alone cannot see that a 3 GiB-per-layer policy is a 96 GiB
# request across 32 layers. Tracking the committed total lets the preflight
# report the cumulative figure that actually explains the failure.
_STAGED_CACHE_COMMITTED_BYTES = 0


def _staged_cache_committed_bytes() -> int:
    return _STAGED_CACHE_COMMITTED_BYTES


def _record_staged_cache_committed_bytes(committed: int) -> None:
    global _STAGED_CACHE_COMMITTED_BYTES
    _STAGED_CACHE_COMMITTED_BYTES += int(committed)


def reset_staged_cache_accounting() -> None:
    """Clear the process-wide staged-cache total (tests and re-initialisation)."""

    global _STAGED_CACHE_COMMITTED_BYTES
    _STAGED_CACHE_COMMITTED_BYTES = 0


@dataclass(frozen=True)
class PreparedTernaryRows:
    """All row encodings prepared before an atomic expert-bank boundary."""

    local_ids: torch.Tensor
    raw_up: torch.Tensor
    raw_dn: torch.Tensor
    raw_gate: torch.Tensor | None
    ternary2_up: torch.Tensor | None = None
    ternary2_dn: torch.Tensor | None = None
    ternary2_gate: torch.Tensor | None = None
    flat2_up: torch.Tensor | None = None
    flat2_dn: torch.Tensor | None = None
    flat2_gate: torch.Tensor | None = None
    fp4_up: torch.Tensor | None = None
    fp4_dn: torch.Tensor | None = None
    fp4_up_t: torch.Tensor | None = None
    fp4_dn_t: torch.Tensor | None = None
    fp4_gate: torch.Tensor | None = None
    fp4_gate_t: torch.Tensor | None = None
    cutlass_up: torch.Tensor | None = None
    cutlass_dn: torch.Tensor | None = None
    cutlass_up_t: torch.Tensor | None = None
    cutlass_dn_t: torch.Tensor | None = None
    cutlass_gate: torch.Tensor | None = None
    cutlass_gate_t: torch.Tensor | None = None
    cutlass_staged: dict[tuple[str, bool], torch.Tensor] | None = None
    raw_up_t: torch.Tensor | None = None
    raw_dn_t: torch.Tensor | None = None
    raw_gate_t: torch.Tensor | None = None
    ready_event: torch.cuda.Event | None = None
    prepare_stream: "torch.cuda.Stream | None" = None

    def is_ready(self) -> bool:
        return self.ready_event is None or bool(self.ready_event.query())

    def tensors(self):
        """Every device buffer produced by preparation, for allocator fencing."""
        for value in self.__dict__.values():
            if torch.is_tensor(value):
                yield value
            elif isinstance(value, dict):
                for nested in value.values():
                    if torch.is_tensor(nested):
                        yield nested

    def select_row(self, index: int) -> "PreparedTernaryRows":
        """One-row view of a batched preparation, for per-member commit.

        A coalesced prepare packs many experts in one kernel storm, but the
        receiver's contract is per-expert: versions chain per key and one
        member can be invalidated while its groupmates activate. Views share
        the batch's storage and ready event, so readiness, allocator fencing
        and the index_copy_ commit behave exactly as if the row had been
        prepared alone.
        """
        import dataclasses as _dc

        values = {}
        for field in _dc.fields(self):
            value = getattr(self, field.name)
            if field.name in ("ready_event", "prepare_stream"):
                values[field.name] = value
            elif torch.is_tensor(value):
                values[field.name] = value[index : index + 1]
            elif isinstance(value, dict):
                values[field.name] = {
                    key: nested[index : index + 1]
                    for key, nested in value.items()
                }
            else:
                values[field.name] = value
        return PreparedTernaryRows(**values)


class SharedStagePool:
    """Double-buffered pinned bf16 D2H staging shared by every MoE layer.

    Copies run on a dedicated SIDE STREAM (ordered after the producing
    compute work via wait_stream, evented per buffer), so layer L+1's sink
    never host-blocks on layer L's copy — with 2 buffers, a fold only ever
    waits on a copy issued two sinks ago (all but always complete).  Host
    residency stays per-model-constant (n_buffers x largest layer).
    """

    def __init__(self, n_buffers: int = 2) -> None:
        self.n_buffers = max(1, int(n_buffers))
        self.bufs: list[dict] = []
        self._rr = 0
        self.side_stream: torch.cuda.Stream | None = None
        self._shape: tuple[int, int, int] | None = None

    @property
    def stage_up(self) -> torch.Tensor | None:  # back-compat introspection
        return self.bufs[0]["up"] if self.bufs else None

    @property
    def stage_dn(self) -> torch.Tensor | None:
        return self.bufs[0]["dn"] if self.bufs else None

    def ensure(self, n_local: int, inter: int, d_in: int, *, pin: bool) -> None:
        need = (
            self._shape is None
            or self._shape[0] < n_local
            or self._shape[1] != inter
            or self._shape[2] != d_in
        )
        if not need:
            return
        n_local = max(n_local, self._shape[0] if self._shape else 0)
        self._shape = (n_local, inter, d_in)
        self.bufs = [
            {
                "up": torch.zeros(n_local, inter, d_in, dtype=torch.bfloat16, pin_memory=pin),
                "dn": torch.zeros(n_local, d_in, inter, dtype=torch.bfloat16, pin_memory=pin),
                "event": torch.cuda.Event() if pin else None,
                "host_ids": torch.empty(n_local, dtype=torch.long, pin_memory=pin)
                if os.environ.get("MESH_OFFLOAD_PINNED_STAGING", "0") == "1" else None,
                "holder": None,
                "ids": None,
                "n": 0,
                "refs": None,
            }
            for _ in range(self.n_buffers)
        ]
        if pin and self.side_stream is None:
            self.side_stream = torch.cuda.Stream()

    def stage(
        self,
        state: "OffloadedExpertState",
        local_ids,
        dW_up: torch.Tensor,
        dW_dn: torch.Tensor,
    ) -> None:
        """Round-robin a buffer (folding its previous contents if still
        pending) and issue side-stream async copies of the layer wgrad stacks."""
        buf = self.bufs[self._rr]
        self._rr = (self._rr + 1) % self.n_buffers
        if buf["holder"] is not None:
            buf["holder"]._fold_buffer(buf)
        n = int(dW_up.shape[0])
        if self.side_stream is not None:
            self.side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side_stream):
                buf["up"][:n].copy_(dW_up, non_blocking=True)
                buf["dn"][:n].copy_(dW_dn, non_blocking=True)
                if buf["host_ids"] is not None and torch.is_tensor(local_ids):
                    buf["host_ids"][:n].copy_(local_ids, non_blocking=True)
                    if local_ids.is_cuda:
                        local_ids.record_stream(self.side_stream)
                    local_ids = buf["host_ids"][:n]
            # Allocator safety: the wgrad stacks are consumed on the side
            # stream; keep refs until the fold so they cannot be reused early.
            dW_up.record_stream(self.side_stream)
            dW_dn.record_stream(self.side_stream)
            buf["event"].record(self.side_stream)
        else:
            buf["up"][:n].copy_(dW_up)
            buf["dn"][:n].copy_(dW_dn)
        buf["holder"] = state
        buf["ids"] = local_ids
        buf["n"] = n
        buf["refs"] = (dW_up, dW_dn)

    def drain_state(self, state: "OffloadedExpertState") -> None:
        for buf in self.bufs:
            if buf["holder"] is state:
                state._fold_buffer(buf)


class SharedCutlassFP4Scratch:
    """Model-shared E2M1 decode storage for every expert layer.

    Production keeps the authoritative execution bank at two bits per weight.
    The existing CUTLASS SM120 kernel consumes packed E2M1, so this pool
    expands one projection immediately before its GEMM and reuses the same
    allocation for the next projection and layer. An opt-in second allocation
    predecodes one future projection on a side stream while the current GEMM
    runs. It remains model-constant rather than multiplying by layer count.
    """

    def __init__(self, device: torch.device | str) -> None:
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError("CUTLASS FP4 scratch requires a CUDA device")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        self.device = resolved_device
        # Per-stream primary scratch: train and eval decode on different
        # streams, and interleaved decoders sharing one buffer corrupt each
        # other's expansions (ac0c non-finite folds after a sync-and-relatch
        # attempt). The buffer is ~54MB, so one per stream is nearly free.
        self._storages: dict[int, torch.Tensor] = {}
        self._capacities: dict[int, int] = {}
        self._prefetch_storage: torch.Tensor | None = None
        self._prefetch_capacity_bytes = 0
        self._prefetch_stream: torch.cuda.Stream | None = None
        self._prefetch_ready: torch.cuda.Event | None = None
        self._prefetch_key: tuple[int, str, bool] | None = None
        self._prefetch_target: torch.Tensor | None = None
        self.expand_calls = 0
        self.prefetch_calls = 0
        self.prefetch_hits = 0
        self.source_bytes = 0
        self.expanded_bytes = 0

    @property
    def capacity_bytes(self) -> int:
        return sum(self._capacities.values()) + self._prefetch_capacity_bytes

    @property
    def prefetch_enabled(self) -> bool:
        return os.environ.get("MESH_CUTLASS_STAGED_PREFETCH", "0") == "1"

    def ensure(self, *, experts: int, n: int, k: int) -> None:
        if experts < 1 or n < 1 or k < 1 or n % 128 or k % 128:
            raise ValueError(
                "CUTLASS staged decode requires positive E/N/K with N and K "
                "divisible by 128"
        )
        required = int(experts) * int(n) * int(k) // 2
        _sh = int(torch.cuda.current_stream(self.device).cuda_stream)
        if required > self._capacities.get(_sh, 0):
            self._storages[_sh] = torch.empty(
                required,
                dtype=torch.uint8,
                device=self.device,
            )
            self._capacities[_sh] = required
        if self.prefetch_enabled and required > self._prefetch_capacity_bytes:
            self._prefetch_storage = torch.empty(
                required,
                dtype=torch.uint8,
                device=self.device,
            )
            self._prefetch_capacity_bytes = required
            self._prefetch_target = None
            self._prefetch_key = None
        if self.prefetch_enabled and self._prefetch_stream is None:
            self._prefetch_stream = torch.cuda.Stream(device=self.device)
            self._prefetch_ready = torch.cuda.Event()

    def expand(
        self,
        packed_kmajor: torch.Tensor,
        *,
        n: int,
        k: int,
        transposed: bool,
    ) -> torch.Tensor:
        from mesh.model.triton_ternary_native import (
            expand_ternary_2bit_kmajor_to_e2m1_nmajor,
        )

        if packed_kmajor.device != self.device:
            raise ValueError("2-bit source and shared CUTLASS scratch differ in device")
        current_stream = torch.cuda.current_stream(self.device)
        stream_handle = int(current_stream.cuda_stream)
        experts = int(packed_kmajor.shape[0])
        self.ensure(experts=experts, n=n, k=k)
        target_shape = (
            (experts, k, n // 2)
            if transposed
            else (experts, n, k // 2)
        )
        target_bytes = math.prod(target_shape)
        _st = self._storages[stream_handle]
        target = _st[:target_bytes].view(target_shape)
        expand_ternary_2bit_kmajor_to_e2m1_nmajor(
            packed_kmajor,
            (n, k),
            transposed=transposed,
            out=target,
        )
        self.expand_calls += 1
        self.source_bytes += int(packed_kmajor.numel())
        self.expanded_bytes += int(target.numel())
        if transposed:
            # 2:4 lives on K. Transposed stacks are not pair-sparse along
            # the contraction dim; cuSPARSELt would clip silently.
            target._mesh_transposed_stack = True
        return target

    def prefetch(
        self,
        packed_kmajor: torch.Tensor,
        *,
        cache_key: tuple[int, str, bool],
        n: int,
        k: int,
        transposed: bool,
        avoid: torch.Tensor,
    ) -> bool:
        """Schedule one future decode unless its GEMM already uses this slot."""

        if not self.prefetch_enabled:
            return False
        from mesh.model.triton_ternary_native import (
            expand_ternary_2bit_kmajor_to_e2m1_nmajor,
        )

        if packed_kmajor.device != self.device:
            raise ValueError("2-bit source and prefetch scratch differ in device")
        experts = int(packed_kmajor.shape[0])
        self.ensure(experts=experts, n=n, k=k)
        assert self._prefetch_storage is not None
        if avoid.data_ptr() == self._prefetch_storage.data_ptr():
            return False
        target_shape = (
            (experts, k, n // 2)
            if transposed
            else (experts, n, k // 2)
        )
        target_bytes = math.prod(target_shape)
        target = self._prefetch_storage[:target_bytes].view(target_shape)
        assert self._prefetch_stream is not None
        assert self._prefetch_ready is not None
        compute_stream = torch.cuda.current_stream(self.device)
        self._prefetch_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self._prefetch_stream):
            expand_ternary_2bit_kmajor_to_e2m1_nmajor(
                packed_kmajor,
                (n, k),
                transposed=transposed,
                out=target,
            )
            self._prefetch_ready.record(self._prefetch_stream)
        packed_kmajor.record_stream(self._prefetch_stream)
        self._prefetch_key = cache_key
        self._prefetch_target = target
        self.prefetch_calls += 1
        self.source_bytes += int(packed_kmajor.numel())
        self.expanded_bytes += int(target.numel())
        return True

    def take_prefetched(
        self,
        cache_key: tuple[int, str, bool],
    ) -> torch.Tensor | None:
        if self._prefetch_key != cache_key or self._prefetch_target is None:
            return None
        assert self._prefetch_ready is not None
        torch.cuda.current_stream(self.device).wait_event(self._prefetch_ready)
        target = self._prefetch_target
        self._prefetch_key = None
        self._prefetch_target = None
        self.prefetch_hits += 1
        return target

    def metrics(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "primary_capacity_bytes": sum(self._capacities.values()),
            "prefetch_capacity_bytes": self._prefetch_capacity_bytes,
            "expand_calls": self.expand_calls,
            "prefetch_calls": self.prefetch_calls,
            "prefetch_hits": self.prefetch_hits,
            "source_bytes": self.source_bytes,
            "expanded_bytes": self.expanded_bytes,
        }


class OffloadedExpertState:
    """Per-MoELayer offload state: GPU int8 stacks + CPU masters/accums.

    Host-shardable (the DDP OOM lesson): `owned_lids` restricts fp32 masters +
    CPU Adam state to this rank's ownership shard, `accum_dtype=bf16` halves
    the all-expert window accumulators, `need_step_buffers=False` drops the
    per-step discard buffers when spike-skip is off, and `shared_stage` lets
    every layer reuse ONE pinned D2H staging buffer (backward is serialized
    per layer, drain-before-reuse keeps it safe).
    """

    def __init__(
        self,
        *,
        layer_key: str,
        expert_ids: list[int],
        n_routed_experts: int,
        t_up: torch.Tensor,  # (n_local, inter, in) int8, device
        t_dn: torch.Tensor,  # (n_local, in, inter) int8, device
        a_up: torch.Tensor,  # (n_local,) fp32, device
        a_dn: torch.Tensor,  # (n_local,) fp32, device
        masters_up: dict[int, torch.Tensor],  # lid -> (inter, in) fp32 cpu (owned only)
        masters_dn: dict[int, torch.Tensor],  # lid -> (in, inter) fp32 cpu (owned only)
        t_gate: torch.Tensor | None = None,  # (n_local, inter, in) int8, device
        a_gate: torch.Tensor | None = None,  # (n_local,) fp32, device
        masters_gate: dict[int, torch.Tensor] | None = None,
        train_wgrads: bool = True,
        owned_lids: set[int] | None = None,
        accum_dtype: torch.dtype = torch.float32,
        need_step_buffers: bool = True,
        shared_stage: "SharedStagePool | None" = None,
        shared_cutlass_scratch: "SharedCutlassFP4Scratch | None" = None,
        accum_device: torch.device | str = "cpu",
        inference_only: bool = False,
    ) -> None:
        """``inference_only`` (the bench loader's exact ternary install): the
        bank is never uploaded into again, so the pinned per-layer upload
        staging and its H2D event are not allocated. Default False = the
        training layout, byte-identical."""
        self.layer_key = layer_key
        self.inference_only = bool(inference_only)
        self.pinned_host_staging = os.environ.get("MESH_OFFLOAD_PINNED_STAGING", "0") == "1"
        self._batch_host_staging = None
        self.expert_ids = list(expert_ids)  # sorted global ids for the local stacks
        self.n_routed_experts = int(n_routed_experts)
        self.t_up, self.t_dn, self.a_up, self.a_dn = t_up, t_dn, a_up, a_dn
        self.t_gate = t_gate
        self.a_gate = a_gate
        self.device = t_up.device
        self._prepare_host_staging = None
        self._packed_host_staging = None
        self._packed_id_readback = None
        if self.pinned_host_staging and self.device.type == "cuda":
            from mesh.runtime.host_staging import HostStaging, BatchedReadback
            self._prepare_host_staging = HostStaging(len(expert_ids), device=self.device)
            self._packed_host_staging = HostStaging(len(expert_ids), device=self.device)
            self._packed_id_readback = BatchedReadback(capacity=len(expert_ids))
        self.inter = int(t_up.shape[1])
        self.d_in = int(t_up.shape[2])
        self.masters_up, self.masters_dn = masters_up, masters_dn
        self.masters_gate = {} if masters_gate is None else masters_gate
        self.expert_activation = "swiglu" if t_gate is not None else "relu2"
        from mesh.model.row_scales import initialize_state
        initialize_state(self)
        if (t_gate is None) != (a_gate is None):
            raise ValueError("SwiGLU gate codes and scales must be provided together")
        if t_gate is not None and t_gate.shape != t_up.shape:
            raise ValueError("SwiGLU gate projection must match the up projection shape")
        self.train_wgrads = bool(train_wgrads)
        n_local = len(self.expert_ids)
        self.owned_lids: set[int] = (
            set(range(n_local)) if owned_lids is None else {int(x) for x in owned_lids}
        )
        # B5 owner adoption (promotion): staged-but-uncommitted masters for
        # experts this rank is ADOPTING. None outside a transaction.
        self._adoption_staged: dict[int, dict[str, torch.Tensor]] | None = None
        self.accum_dtype = accum_dtype
        self.need_step_buffers = bool(need_step_buffers)
        self.shared_stage = shared_stage
        self.shared_cutlass_scratch = shared_cutlass_scratch
        device = t_up.device
        self.accum_device = torch.device(accum_device)
        self.gpu_accums = self.accum_device.type == "cuda"
        g2l = torch.full((self.n_routed_experts,), -1, dtype=torch.long, device=device)
        if expert_ids:
            g2l[torch.tensor(self.expert_ids, dtype=torch.long, device=device)] = torch.arange(
                len(self.expert_ids), dtype=torch.long, device=device
            )
        self.g2l = g2l
        self.lid_of = {int(eid): i for i, eid in enumerate(self.expert_ids)}
        # Cached fixed roster for the sync-free dispatch path. Keeping
        # zero-count experts in the launch metadata is mathematically inert
        # and avoids CUDA nonzero() synchronizing the host every microbatch.
        self.all_lids = torch.arange(n_local, dtype=torch.long, device=device)
        inter, d_in = t_up.shape[1], t_up.shape[2]
        if self.shared_cutlass_scratch is not None:
            self.shared_cutlass_scratch.ensure(
                experts=n_local,
                n=((int(inter) + 127) // 128) * 128,
                k=((int(d_in) + 127) // 128) * 128,
            )
            self.shared_cutlass_scratch.ensure(
                experts=n_local,
                n=((int(d_in) + 127) // 128) * 128,
                k=((int(inter) + 127) // 128) * 128,
            )
        pin = device.type == "cuda"
        # Window accumulators (the FAA accumulation buffers) — held for ALL
        # local-stack experts on every rank.  Round C: on CUDA these live on
        # the GPU (bf16) so the sink is a pure device-side index_add_ — the
        # 6.2GB/step D2H that dominated the measured phase table disappears;
        # only the ~36 due experts' reduced slices ever cross PCIe (in the
        # boundary worker, off the step path).
        if self.train_wgrads:
            self.accum_up = torch.zeros(
                n_local, inter, d_in, dtype=accum_dtype, device=self.accum_device
            )
            self.accum_dn = torch.zeros(
                n_local, d_in, inter, dtype=accum_dtype, device=self.accum_device
            )
        else:
            # Exact-base ReLoRA trains only the low-rank adapters. Allocating
            # full expert-gradient windows here would erase most of its HBM
            # advantage even though the offload sink can never consume them.
            self.accum_up = torch.empty(0, dtype=accum_dtype, device=self.accum_device)
            self.accum_dn = torch.empty(0, dtype=accum_dtype, device=self.accum_device)
        # Per-STEP accumulators: sinks fold micro wgrads here first; the
        # harness COMMITS them into the window accumulators once per optimizer
        # step — or DISCARDS them wholesale on a spike-skip.  Only needed when
        # a discard can happen (spike-skip armed); otherwise sinks fold
        # straight into the window accumulators.
        if self.need_step_buffers and self.train_wgrads:
            self.step_up = torch.zeros(
                n_local, inter, d_in, dtype=accum_dtype, device=self.accum_device
            )
            self.step_dn = torch.zeros(
                n_local, d_in, inter, dtype=accum_dtype, device=self.accum_device
            )
        else:
            self.step_up = None
            self.step_dn = None
        # GPU-mode touched tracking: a device-side mask (no per-layer host
        # syncs; the harness reads ONE concatenated mask per step).
        self.touched_mask = (
            torch.zeros(n_local, dtype=torch.uint8, device=self.accum_device)
            if self.gpu_accums and self.train_wgrads
            else None
        )
        # Pinned bf16 staging for async D2H of per-micro wgrads — CPU-accum
        # mode only (per-state unless a SharedStagePool is provided).
        if self.gpu_accums or not self.train_wgrads:
            self.stage_up = None
            self.stage_dn = None
        elif shared_stage is None:
            self.stage_up = torch.zeros(n_local, inter, d_in, dtype=torch.bfloat16, pin_memory=pin)
            self.stage_dn = torch.zeros(n_local, d_in, inter, dtype=torch.bfloat16, pin_memory=pin)
        else:
            self.stage_up = None
            self.stage_dn = None
            shared_stage.ensure(n_local, inter, d_in, pin=pin)
        # Pinned int8 staging for async H2D of requantized boundary uploads
        # (requantize_and_upload; the batched receive path stages its own
        # rows). An inference-only bank never uploads: empty tensors keep
        # estimate_host_bytes' numel() reads valid and make any stray upload
        # fail loudly on the shape instead of silently succeeding.
        if self.inference_only:
            self.upload_up = torch.empty(0, dtype=torch.int8)
            self.upload_dn = torch.empty(0, dtype=torch.int8)
        else:
            self.upload_up = torch.zeros(inter, d_in, dtype=torch.int8, pin_memory=pin)
            self.upload_dn = torch.zeros(d_in, inter, dtype=torch.int8, pin_memory=pin)
        self.stage_ids = (
            torch.empty(n_local, dtype=torch.long, pin_memory=pin)
            if self.pinned_host_staging and self.stage_up is not None else None
        )
        self._pending = None  # local ids (list or GPU tensor) staged, awaiting drain
        self._event = torch.cuda.Event() if device.type == "cuda" else None
        self._h2d_event = (
            torch.cuda.Event() if device.type == "cuda" and not self.inference_only else None
        )
        self._h2d_inflight = False
        self.freed_param_bytes = 0
        # Experts that produced a wgrad since the last consume (per optimizer step).
        self.touched_since_consume: set[int] = set()
        # CPU Adam replay state per OWNED local expert.
        self.opt_state: dict[int, dict[str, torch.Tensor | float]] = {}
        # Owner-master lane fence (installed by FederatedReLoRAAdamW under
        # MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1): readers of the fp32
        # masters that cannot reach the optimizer call it before reading.
        self.owner_master_fence = None
        # Window-cached dequantized bf16 stacks for the non-native path
        # (weights are frozen within the FAA window; rows refresh on boundary
        # uploads).  Lazy — the native path never materializes it.
        self._w_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        # Native dgrad consumes transposed ternary stacks. They are constant
        # throughout an FAA window, so cache the contiguous transpose once and
        # refresh only boundary rows instead of copying both full stacks on
        # every microbatch. Allocation is delayed until expert Parameters have
        # been de-registered to avoid an installation-time peak.
        self._cache_native_transpose = (
            device.type == "cuda"
            and os.environ.get("MESH_OFFLOAD_CACHE_TRANSPOSE", "1") == "1"
        )
        self._t_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._t_gate_cache: torch.Tensor | None = None
        # SM120 FP8xFP4 execution cache. Each tensor is exact ternary E2M1,
        # packed K-major at half a byte per weight. It is built once and only
        # refreshed for due expert rows. In cache-source mode, the forward
        # cache is also the lossless boundary/wire source of truth.
        self._fp4_cache: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None
        # CUTLASS consumes N-major packed E2M1 weights. Keep this separate
        # during rollout so the validated Triton K-major path remains an
        # immediate fallback; once CUTLASS is the default these caches replace
        # rather than augment the K-major copies.
        self._fp4_cutlass_cache: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None
        self._fp4_gate_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fp4_cutlass_gate_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fp4_cutlass_staged_cache: (
            dict[tuple[str, bool], torch.Tensor] | None
        ) = None
        self._cutlass_weight_scale_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._fp4_single_cache = False
        self._packed_source_up: torch.Tensor | None = None
        self._packed_source_dn: torch.Tensor | None = None
        self._packed_source_gate: torch.Tensor | None = None
        self._fp4_cache_is_source = False
        self._fp4_cutlass_cache_is_source = False
        self._ternary2_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._ternary2_gate_cache: torch.Tensor | None = None
        self._ternary2_cache_is_source = False
        self._ternary2_source_on_host = False
        # Sparse NVFP4 compressed slots, invalidated when 2-bit codes fold.
        self._sparse_fp4_epoch = 0
        self._sparse_fp4_slots: dict[str, tuple[int, list]] = {}
        # Telemetry (harness reads + resets).
        self.d2h_ms = 0.0
        self.h2d_ms = 0.0
        self.cpu_replay_ms = 0.0
        self.cpu_replay_fused_calls = 0
        self.cpu_replay_eager_calls = 0
        self.upload_bytes = 0
        self.wgrad_ms = 0.0
        self.dgrad_ms = 0.0
        self.pad_ms = 0.0
        self.cutlass_max_count = 0

    # -- backward wgrad sink -------------------------------------------------
    def _step_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Where sinks land: step buffers when discard must be possible,
        otherwise straight into the window accumulators."""
        if not self.train_wgrads:
            raise RuntimeError("frozen exact expert bases have no full-wgrad target")
        if self.need_step_buffers:
            return self.step_up, self.step_dn
        return self.accum_up, self.accum_dn

    @staticmethod
    def _ids_list(local_ids) -> list[int]:
        """GPU id tensors convert HERE (a point that already host-blocks),
        never inline in backward."""
        if torch.is_tensor(local_ids):
            return [int(x) for x in local_ids.tolist()]
        return list(local_ids)

    def _fold_buffer(self, buf: dict) -> None:
        """Fold one pool buffer's staged wgrads into the step target."""
        t0 = time.perf_counter()
        if buf["event"] is not None:
            buf["event"].synchronize()
        ids = self._ids_list(buf["ids"])
        n = buf["n"]
        tu, td = self._step_target()
        idx = torch.tensor(ids, dtype=torch.long)
        tu.index_add_(0, idx, buf["up"][:n].to(tu.dtype))
        td.index_add_(0, idx, buf["dn"][:n].to(td.dtype))
        self.touched_since_consume.update(ids)
        buf["holder"] = None
        buf["ids"] = None
        buf["n"] = 0
        buf["refs"] = None
        self.d2h_ms += (time.perf_counter() - t0) * 1000.0

    def drain(self) -> None:
        """Fold all pending staged wgrads into the step target (batched)."""
        if self.shared_stage is not None:
            self.shared_stage.drain_state(self)
        if self._pending is None:
            return
        t0 = time.perf_counter()
        if self._event is not None:
            self._event.synchronize()
        ids = self._ids_list(self._pending)
        su, sd = self.stage_up, self.stage_dn
        tu, td = self._step_target()
        n = len(ids)
        idx = torch.tensor(ids, dtype=torch.long)
        # Staging rows are POSITIONAL (row i = ids[i]); the accumulate is ONE
        # index_add_ per matrix per layer per micro, never a per-expert loop.
        tu.index_add_(0, idx, su[:n].to(tu.dtype))
        td.index_add_(0, idx, sd[:n].to(td.dtype))
        self.touched_since_consume.update(ids)
        self._pending = None
        self.d2h_ms += (time.perf_counter() - t0) * 1000.0

    def sink(self, local_ids, dW_up: torch.Tensor, dW_dn: torch.Tensor) -> None:
        """Receive per-active-expert wgrads from backward.

        dW_up: (n_active, inter, in), dW_dn: (n_active, in, inter) — device
        tensors, CONTIGUOUS stacks.  local_ids may be a GPU tensor (preferred:
        no inline host sync) or a list.  On CUDA with a shared pool the copy
        runs on the pool's side stream (double-buffered — no host block here);
        otherwise it stages on the current stream.  On CPU: one index_add_
        per matrix.
        """
        if not self.train_wgrads:
            return
        n = int(dW_up.shape[0])
        if n == 0:
            return
        t0 = time.perf_counter()
        if self.gpu_accums:
            # Round C: pure device-side accumulate — ZERO D2H in the step
            # path (the measured 22.8s/step sink elephant).  local_ids stays
            # a device tensor; no host syncs of any kind.
            idx = (
                local_ids
                if torch.is_tensor(local_ids)
                else torch.tensor(local_ids, dtype=torch.long, device=dW_up.device)
            )
            tu, td = self._step_target()
            tu.index_add_(0, idx, dW_up.detach().to(tu.dtype))
            td.index_add_(0, idx, dW_dn.detach().to(td.dtype))
            self.touched_mask.index_fill_(0, idx, 1)
            self.d2h_ms += (time.perf_counter() - t0) * 1000.0
            return
        if self._event is not None:
            if self.shared_stage is not None:
                self.shared_stage.stage(self, local_ids, dW_up.detach(), dW_dn.detach())
            else:
                self.drain()
                self.stage_up[:n].copy_(dW_up, non_blocking=True)
                self.stage_dn[:n].copy_(dW_dn, non_blocking=True)
                if self.stage_ids is not None and torch.is_tensor(local_ids):
                    self.stage_ids[:n].copy_(local_ids, non_blocking=True)
                    local_ids = self.stage_ids[:n]
                self._event.record()
                self._pending = local_ids
        else:
            ids = self._ids_list(local_ids)
            tu, td = self._step_target()
            idx = torch.tensor(ids, dtype=torch.long)
            src_up = dW_up.to("cpu", tu.dtype) if dW_up.device != tu.device else dW_up.to(tu.dtype)
            src_dn = dW_dn.to("cpu", td.dtype) if dW_dn.device != td.device else dW_dn.to(td.dtype)
            tu.index_add_(0, idx, src_up)
            td.index_add_(0, idx, src_dn)
            self.touched_since_consume.update(ids)
        self.d2h_ms += (time.perf_counter() - t0) * 1000.0

    def commit_step(self) -> set[int]:
        """Fold this optimizer step's wgrads into the window accumulators.

        Returns (and clears) the touched-local-id set in CPU-accum mode; in
        GPU-accum mode returns an empty set — the harness reads
        `touched_mask` (device-side, one concatenated host sync per step)
        and zeroes it after counting.  Call once per optimizer step AFTER the
        spike-skip decision.
        """
        if self.gpu_accums:
            if self.need_step_buffers:
                # Untouched rows are zero — full-tensor adds are cheap device
                # ops and keep this path sync-free.
                self.accum_up.add_(self.step_up)
                self.accum_dn.add_(self.step_dn)
                self.step_up.zero_()
                self.step_dn.zero_()
            return set()
        self.drain()
        touched = self.touched_since_consume
        self.touched_since_consume = set()
        if self.need_step_buffers:
            for lid in touched:
                self.accum_up[lid].add_(self.step_up[lid])
                self.accum_dn[lid].add_(self.step_dn[lid])
                self.step_up[lid].zero_()
                self.step_dn[lid].zero_()
        # else: sinks already landed in the window accumulators.
        return touched

    def discard_step(self) -> None:
        """Drop this step's wgrads without committing (spike-skip path)."""
        if not self.need_step_buffers:
            raise RuntimeError(
                "offload discard_step requires step buffers — construct the "
                "state with need_step_buffers=True when spike-skip is armed"
            )
        if self.gpu_accums:
            self.step_up.zero_()
            self.step_dn.zero_()
            self.touched_mask.zero_()
            return
        self.drain()
        for lid in self.touched_since_consume:
            self.step_up[lid].zero_()
            self.step_dn[lid].zero_()
        self.touched_since_consume = set()

    def consume_touched(self) -> set[int]:
        """Back-compat alias for commit_step()."""
        return self.commit_step()

    # -- B5 owner adoption (promotion transaction) -----------------------------
    @torch.no_grad()
    def prepare_owner_adoption(
        self, staged_masters: dict[int, dict[str, torch.Tensor]]
    ) -> None:
        """Stage fp32 masters for experts this rank is ADOPTING.

        ``staged_masters``: lid -> {"up": (inter, in), "down": (in, inter),
        "gate": (inter, in) when the stack has gates}. No visible state
        changes until commit; abort leaves zero trace. Masters follow the
        construction-time device policy (MESH_OFFLOAD_OWNER_MASTER_DEVICE).
        """
        if self._adoption_staged is not None:
            raise RuntimeError(
                "owner adoption already prepared; commit or abort first"
            )
        if not staged_masters:
            raise ValueError("owner adoption requires at least one expert")
        n_local = len(self.expert_ids)
        has_gate = self.t_gate is not None
        policy = (
            os.environ.get("MESH_OFFLOAD_OWNER_MASTER_DEVICE", "cpu")
            .strip()
            .lower()
        )
        master_device = (
            self.device if policy == "gpu" else torch.device("cpu")
        )
        pin = self.device.type == "cuda" and master_device.type == "cpu"
        staged: dict[int, dict[str, torch.Tensor]] = {}
        for lid, projections in staged_masters.items():
            lid = int(lid)
            if not 0 <= lid < n_local:
                raise ValueError(f"adopted lid {lid} outside local stack")
            if lid in self.owned_lids or lid in self.masters_up:
                raise RuntimeError(
                    f"lid {lid} already owned; adoption would clobber the "
                    "resident fp32 master"
                )
            expected = {"up", "down"} | ({"gate"} if has_gate else set())
            if set(projections) != expected:
                raise ValueError(
                    f"lid {lid} staged projections {sorted(projections)} != "
                    f"{sorted(expected)}"
                )
            # Geometry from the construction-time dims, not ``t_up.shape``:
            # under the compact 2-bit / FP4 source the int8 banks are size-0
            # placeholders (compact_ternary2_source) and ``shape[1:]`` is ().
            shapes = {
                "up": (self.inter, self.d_in),
                "down": (self.d_in, self.inter),
                "gate": (self.inter, self.d_in),
            }
            row: dict[str, torch.Tensor] = {}
            for name, tensor in projections.items():
                if tuple(tensor.shape) != shapes[name]:
                    raise ValueError(
                        f"lid {lid} {name} master shape {tuple(tensor.shape)}"
                        f" != {shapes[name]}"
                    )
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(
                        f"lid {lid} {name} master is not finite"
                    )
                value = tensor.detach().float().to(master_device).clone()
                if pin:
                    value = value.pin_memory()
                row[name] = value
            staged[lid] = row
        self._adoption_staged = staged

    @torch.no_grad()
    def commit_owner_adoption(self) -> list[int]:
        """Make staged masters visible + extend ``owned_lids``. Atomic under
        the GIL: callers hold the promotion fences (no fold in flight)."""
        staged = self._adoption_staged
        if staged is None:
            raise RuntimeError("no owner adoption prepared")
        fence = getattr(self, "owner_master_fence", None)
        if fence is not None:
            # Owner-master lane: no landing may be in flight when the
            # master maps flip (the coordinator fences first; belt here).
            fence()
        for lid, row in staged.items():
            self.masters_up[lid] = row["up"]
            self.masters_dn[lid] = row["down"]
            if "gate" in row:
                self.masters_gate[lid] = row["gate"]
        adopted = sorted(staged)
        self.owned_lids |= set(adopted)
        self._adoption_staged = None
        return adopted

    def abort_owner_adoption(self) -> None:
        self._adoption_staged = None

    @torch.no_grad()
    def demote_owner_rows(self, lids: "list[int]") -> list[int]:
        """Inverse of commit_owner_adoption (planned handoff demotion,
        promotion_trigger): drop the fp32 masters of ``lids`` and remove
        them from ``owned_lids``. Callers hold the promotion fences (no
        fold/owner step in flight) and have already rebuilt the runtime's
        owner structures without these rows. Unknown/unowned lids are a
        loud error — silently 'demoting' a row this rank never owned
        would hide a role-map disagreement."""
        released: list[int] = []
        for lid in sorted({int(x) for x in lids}):
            if lid not in self.owned_lids and lid not in self.masters_up:
                raise RuntimeError(f"lid {lid} is not owned; nothing to demote")
            fence = getattr(self, "owner_master_fence", None)
            if fence is not None:
                fence()
            self.masters_up.pop(lid, None)
            self.masters_dn.pop(lid, None)
            self.masters_gate.pop(lid, None)
            self.owned_lids.discard(lid)
            released.append(lid)
        return released

    # -- helpers ---------------------------------------------------------------
    def dequant_stacks(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Window-cached exact dequantized stacks (n_local, ...) for bmm.

        Built once per FAA window (weights frozen between boundaries); rows
        refresh in-place via refresh_dequant_rows on boundary uploads."""
        if self.has_compact_fp4_source:
            raise RuntimeError("compact FP4 source mode does not materialize BF16 weight stacks")
        if self._w_cache is None or self._w_cache[0].dtype != dtype:
            w_up = self.t_up.to(torch.float32).mul_(self.a_up.view(self.a_up.shape[0], -1, 1)).to(dtype)
            w_dn = self.t_dn.to(torch.float32).mul_(self.a_dn.view(self.a_dn.shape[0], -1, 1)).to(dtype)
            self._w_cache = (w_up, w_dn)
        return self._w_cache

    def prepare_native_caches(self) -> None:
        native_format = os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
        if native_format == "fp8_fp4_2bit":
            self.prepare_ternary2_caches()
            if os.environ.get("MESH_OFFLOAD_CUTLASS_STAGED_2BIT", "0") == "1":
                self.prepare_cutlass_staged_caches()
            if os.environ.get("MESH_OFFLOAD_2BIT_CACHE_SOURCE", "1") == "1":
                self.compact_ternary2_source()
            return
        if native_format == "fp8_fp4":
            self.prepare_fp4_caches()
            if (
                os.environ.get("MESH_OFFLOAD_FP4_PACKED_SOURCE", "0") == "1"
                or os.environ.get("MESH_OFFLOAD_FP4_CACHE_SOURCE", "0") == "1"
            ):
                self.compact_fp4_source()
            return
        if self._cache_native_transpose and self._t_cache is None:
            self._t_cache = (
                self.t_up.transpose(1, 2).contiguous(),
                self.t_dn.transpose(1, 2).contiguous(),
            )
            if self.t_gate is not None:
                self._t_gate_cache = self.t_gate.transpose(1, 2).contiguous()

    @staticmethod
    def _pack_fp4_kmajor(t: torch.Tensor) -> torch.Tensor:
        from mesh.model.triton_ternary_native import pack_ternary_e2m1

        return pack_ternary_e2m1(t).transpose(1, 2).contiguous()

    @staticmethod
    def _pack_fp4_nmajor(t: torch.Tensor) -> torch.Tensor:
        from mesh.model.triton_ternary_native import pack_ternary_e2m1

        return pack_ternary_e2m1(t).contiguous()

    @classmethod
    def _pack_fp4_nmajor_aligned(cls, t: torch.Tensor) -> torch.Tensor:
        """Pack a logical projection into a CUTLASS-aligned physical tile."""

        n, k = (int(t.shape[-2]), int(t.shape[-1]))
        padded_n = ((n + 127) // 128) * 128
        padded_k = ((k + 127) // 128) * 128
        if (padded_n, padded_k) != (n, k):
            t = torch.nn.functional.pad(
                t,
                (0, padded_k - k, 0, padded_n - n),
            )
        return cls._pack_fp4_nmajor(t)

    @staticmethod
    def _pack_ternary2_kmajor(t: torch.Tensor) -> torch.Tensor:
        from mesh.model.triton_ternary_native import pack_ternary_2bit_kmajor

        return pack_ternary_2bit_kmajor(t)

    def prepare_ternary2_caches(self) -> None:
        """Build one exact 2-bit source per projection for forward and dgrad."""

        if self._ternary2_cache is not None:
            return
        if not self.t_up.numel() or not self.t_dn.numel():
            raise RuntimeError("2-bit execution cache requires resident ternary sources")
        self._ternary2_cache = (
            self._pack_ternary2_kmajor(self.t_up),
            self._pack_ternary2_kmajor(self.t_dn),
        )
        if self.t_gate is not None:
            self._ternary2_gate_cache = self._pack_ternary2_kmajor(self.t_gate)

    @staticmethod
    def _staged_cache_entry_bytes(tensor: torch.Tensor, transposed: bool) -> int:
        """Bytes ``_pack_fp4_nmajor_aligned`` would produce, without allocating.

        E2M1 packs two nibbles per byte along the (128-aligned) K axis, so the
        physical tile is ``experts * padded_n * padded_k / 2`` bytes.
        """

        n, k = int(tensor.shape[-2]), int(tensor.shape[-1])
        if transposed:
            n, k = k, n
        padded_n = ((n + 127) // 128) * 128
        padded_k = ((k + 127) // 128) * 128
        leading = 1
        for extent in tensor.shape[:-2]:
            leading *= int(extent)
        return leading * padded_n * padded_k // 2

    def projected_cutlass_staged_cache_bytes(self) -> int:
        """Size of the staged E2M1 cache this bank *would* allocate.

        Pure: allocates nothing, so it is safe to call for telemetry or from a
        preflight before the memory is committed.
        """

        selected = _parse_cutlass_staged_cache_policy(
            os.environ.get("MESH_OFFLOAD_CUTLASS_STAGED_CACHE", "none")
        )
        source = {"up": self.t_up, "down": self.t_dn, "gate": self.t_gate}
        total = 0
        for projection, transposed in sorted(selected):
            tensor = source[projection]
            if tensor is None or not tensor.numel():
                continue
            total += self._staged_cache_entry_bytes(tensor, transposed)
        return total

    @staticmethod
    def _staged_cache_budget_policy() -> str | None:
        """Configured staged-cache budget policy, or ``None`` when disabled."""

        policy = os.environ.get(
            "MESH_OFFLOAD_CUTLASS_STAGED_CACHE_BUDGET", "off"
        ).strip().lower()
        return None if policy in {"", "off", "0"} else policy

    def _check_staged_cache_budget(self, projected: int) -> None:
        """Refuse a staged E2M1 cache that cannot fit, before allocating it.

        ``MESH_OFFLOAD_CUTLASS_STAGED_CACHE=all`` retains six full E2M1 copies
        of the routed bank -- 3 GiB per layer at the 107B C=8 geometry, 96 GiB
        across 32 layers, which exceeds a 96 GiB card on its own. Nothing used
        to report that until the allocator failed partway through building the
        caches, by which point the message named a 512 MiB tile rather than the
        policy that asked for 96 GiB.

        Default (unset/``off``) keeps the shipped behaviour: no check at all.
        ``auto`` sizes the check against currently free VRAM; an explicit float
        is a hard cap in GiB on the cumulative staged total for this process.
        """

        gib = 1 << 30
        cumulative = _staged_cache_committed_bytes() + projected
        policy = self._staged_cache_budget_policy()
        if policy is None:
            return
        if policy == "auto":
            if not torch.cuda.is_available() or self.t_up.device.type != "cuda":
                return
            free, _total = torch.cuda.mem_get_info(self.t_up.device)
            if projected <= free:
                return
            limit_note = f"only {free / gib:.2f} GiB of VRAM is free"
        else:
            try:
                cap = float(policy)
            except ValueError as error:
                raise ValueError(
                    "MESH_OFFLOAD_CUTLASS_STAGED_CACHE_BUDGET must be off, "
                    f"auto, or a float number of GiB, got {policy!r}"
                ) from error
            if cumulative <= cap * gib:
                return
            limit_note = f"the configured cap is {cap:.2f} GiB"
        raise RuntimeError(
            "staged CUTLASS E2M1 cache does not fit: "
            f"MESH_OFFLOAD_CUTLASS_STAGED_CACHE="
            f"{os.environ.get('MESH_OFFLOAD_CUTLASS_STAGED_CACHE', 'none')!r} "
            f"needs {projected / gib:.2f} GiB for this bank "
            f"({cumulative / gib:.2f} GiB cumulative across banks so far) but "
            f"{limit_note}. Retain fewer projections (for example "
            "'up_fwd,down_fwd') or set MESH_OFFLOAD_CUTLASS_STAGED_CACHE=none."
        )

    def prepare_cutlass_staged_caches(self) -> None:
        """Retain only selected E2M1 projections beside the 2-bit source."""

        if self._fp4_cutlass_staged_cache is not None:
            return
        selected = _parse_cutlass_staged_cache_policy(
            os.environ.get("MESH_OFFLOAD_CUTLASS_STAGED_CACHE", "none")
        )
        if not selected:
            self._fp4_cutlass_staged_cache = {}
            return
        if os.environ.get("MESH_OFFLOAD_CUTLASS_MXFP8", "0") != "1":
            raise RuntimeError("staged CUTLASS caches require the CUTLASS execution path")
        if self.shared_cutlass_scratch is None:
            raise RuntimeError("staged CUTLASS caches require shared decode scratch")
        if not self.t_up.numel() or not self.t_dn.numel():
            raise RuntimeError(
                "staged CUTLASS caches must be prepared before compacting INT8 sources"
            )

        source = {
            "up": self.t_up,
            "down": self.t_dn,
            "gate": self.t_gate,
        }
        if self._staged_cache_budget_policy() is not None:
            self._check_staged_cache_budget(
                self.projected_cutlass_staged_cache_bytes()
            )
        cache: dict[tuple[str, bool], torch.Tensor] = {}
        for projection, transposed in sorted(selected):
            tensor = source[projection]
            if tensor is None:
                continue
            if transposed:
                tensor = tensor.transpose(1, 2)
            cache[(projection, transposed)] = (
                self._pack_fp4_nmajor_aligned(tensor)
            )
        self._fp4_cutlass_staged_cache = cache
        _record_staged_cache_committed_bytes(
            sum(tensor.numel() * tensor.element_size() for tensor in cache.values())
        )

    @property
    def cutlass_staged_cache_bytes(self) -> int:
        cache = self._fp4_cutlass_staged_cache or {}
        return sum(tensor.numel() * tensor.element_size() for tensor in cache.values())

    @property
    def cutlass_staged_cache_keys(self) -> tuple[str, ...]:
        cache = self._fp4_cutlass_staged_cache or {}
        return tuple(
            f"{projection}_{'bwd' if transposed else 'fwd'}"
            for projection, transposed in sorted(cache)
        )

    def compact_ternary2_source(self) -> None:
        """Release INT8 sources after the direct-2bit execution bank is ready."""

        if self._ternary2_cache_is_source:
            return
        self.prepare_ternary2_caches()
        if os.environ.get("MESH_OFFLOAD_2BIT_HOST_SOURCE", "0") == "1":
            required = {
                ("up", False),
                ("down", False),
                ("up", True),
                ("down", True),
            }
            if self.t_gate is not None:
                required.update({("gate", False), ("gate", True)})
            staged = self._fp4_cutlass_staged_cache or {}
            missing = required.difference(staged)
            if missing:
                names = ", ".join(
                    f"{projection}_{'bwd' if transposed else 'fwd'}"
                    for projection, transposed in sorted(missing)
                )
                raise RuntimeError(
                    "host 2-bit source requires every token-path CUTLASS cache; "
                    f"missing {names}"
                )
            assert self._ternary2_cache is not None

            def _pinned_host_copy(source: torch.Tensor) -> torch.Tensor:
                target = torch.empty(
                    source.shape,
                    dtype=source.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                target.copy_(source)
                return target

            self._ternary2_cache = tuple(
                _pinned_host_copy(source) for source in self._ternary2_cache
            )
            if self._ternary2_gate_cache is not None:
                self._ternary2_gate_cache = _pinned_host_copy(
                    self._ternary2_gate_cache
                )
            self._ternary2_source_on_host = True
        self._ternary2_cache_is_source = True
        self.t_up = torch.empty(0, dtype=torch.int8, device=self.device)
        self.t_dn = torch.empty(0, dtype=torch.int8, device=self.device)
        if self.t_gate is not None:
            self.t_gate = torch.empty(0, dtype=torch.int8, device=self.device)

    def _unpack_host_ternary2_rows(
        self,
        packed: torch.Tensor,
        local_ids: torch.Tensor,
        output_shape: tuple[int, int],
    ) -> torch.Tensor:
        """Upload only selected packed rows before decoding on the GPU."""

        from mesh.model.triton_ternary_native import (
            unpack_ternary_2bit_kmajor_rows,
        )

        if packed.device.type != "cpu" or not packed.is_pinned():
            raise RuntimeError("host 2-bit source must use pinned CPU storage")
        if self._packed_host_staging is not None:
            staging = self._packed_host_staging
            with staging.lock:
                staging.acquire()
                host_ids = self._packed_id_readback.read([local_ids.detach().long()])[0]
                # index_select normally allocates a pageable result even when
                # its input is pinned. Supply a persistent pinned output.
                selected = staging.gather(str(tuple(packed.shape[1:])), packed, host_ids)
                selected_gpu = selected.to(self.device, non_blocking=True)
                staging.record()
        else:
            host_ids = local_ids.detach().to(device="cpu", dtype=torch.long)
            selected = packed.index_select(0, host_ids)
            selected_gpu = selected.to(self.device, non_blocking=True)
        selected_ids = torch.arange(
            selected_gpu.shape[0],
            device=self.device,
            dtype=torch.long,
        )
        return unpack_ternary_2bit_kmajor_rows(
            selected_gpu,
            selected_ids,
            output_shape,
        )

    def prepare_fp4_caches(self) -> None:
        """Build persistent exact-E2M1 forward and dgrad weight caches."""
        use_cutlass = os.environ.get("MESH_OFFLOAD_CUTLASS_MXFP8", "0") == "1"
        cutlass_only = (
            use_cutlass
            and os.environ.get("MESH_OFFLOAD_CUTLASS_ONLY_CACHE", "0") == "1"
        )
        if self._fp4_cache is not None and (
            not use_cutlass or self._fp4_cutlass_cache is not None
        ):
            return
        if cutlass_only and self._fp4_cutlass_cache is not None:
            return
        if use_cutlass and self._fp4_cutlass_cache is None:
            self._fp4_cutlass_cache = (
                self._pack_fp4_nmajor(self.t_up),
                self._pack_fp4_nmajor(self.t_dn),
                self._pack_fp4_nmajor(self.t_up.transpose(1, 2)),
                self._pack_fp4_nmajor(self.t_dn.transpose(1, 2)),
            )
            if self.t_gate is not None:
                self._fp4_cutlass_gate_cache = (
                    self._pack_fp4_nmajor(self.t_gate),
                    self._pack_fp4_nmajor(self.t_gate.transpose(1, 2)),
                )
        if cutlass_only:
            self._fp4_single_cache = False
            return
        fp4_up = self._pack_fp4_kmajor(self.t_up)
        fp4_dn = self._pack_fp4_kmajor(self.t_dn)
        fp4_gate = (
            self._pack_fp4_kmajor(self.t_gate)
            if self.t_gate is not None
            else None
        )
        self._fp4_single_cache = (
            os.environ.get("MESH_OFFLOAD_FP4_SINGLE_CACHE", "0") == "1"
        )
        if self._fp4_single_cache:
            # The dgrad kernel reads these forward caches through an exact
            # in-register transpose view, so aliases replace two full copies.
            self._fp4_cache = (fp4_up, fp4_dn, fp4_up, fp4_dn)
            if fp4_gate is not None:
                self._fp4_gate_cache = (fp4_gate, fp4_gate)
        else:
            self._fp4_cache = (
                fp4_up,
                fp4_dn,
                self._pack_fp4_kmajor(self.t_up.transpose(1, 2)),
                self._pack_fp4_kmajor(self.t_dn.transpose(1, 2)),
            )
            if fp4_gate is not None:
                assert self.t_gate is not None
                self._fp4_gate_cache = (
                    fp4_gate,
                    self._pack_fp4_kmajor(self.t_gate.transpose(1, 2)),
                )

    @property
    def fp4_single_cache(self) -> bool:
        return self._fp4_single_cache

    @property
    def has_compact_fp4_source(self) -> bool:
        return (
            self._packed_source_up is not None
            or self._fp4_cache_is_source
            or self._fp4_cutlass_cache_is_source
            or self._ternary2_cache_is_source
        )

    def compact_fp4_source(self) -> None:
        """Replace full INT8 source stacks with exact packed 2-bit storage."""
        if self.has_compact_fp4_source:
            return
        if self._fp4_cache is None and self._fp4_cutlass_cache is None:
            self.prepare_fp4_caches()
        if os.environ.get("MESH_OFFLOAD_FP4_CACHE_SOURCE", "0") == "1":
            if self._fp4_cache is not None:
                self._fp4_cache_is_source = True
            elif self._fp4_cutlass_cache is not None:
                self._fp4_cutlass_cache_is_source = True
            else:
                raise RuntimeError("no FP4 cache is available as compact source")
        else:
            from mesh.model.triton_ternary_native import pack_ternary_2bit

            self._packed_source_up = pack_ternary_2bit(self.t_up)
            self._packed_source_dn = pack_ternary_2bit(self.t_dn)
            if self.t_gate is not None:
                self._packed_source_gate = pack_ternary_2bit(self.t_gate)
        # Keep device-carrying sentinels for compatibility with state/device
        # introspection, but release both full one-byte-per-weight tensors.
        self.t_up = torch.empty(0, dtype=torch.int8, device=self.device)
        self.t_dn = torch.empty(0, dtype=torch.int8, device=self.device)
        if self.t_gate is not None:
            self.t_gate = torch.empty(0, dtype=torch.int8, device=self.device)

    def _assert_row_ids(self, local_ids: torch.Tensor) -> None:
        # The 2-bit unpack kernel bounds-checks offsets but NOT the expert
        # index: a stale/-1 lid reaches `packed + expert*STRIDE_E` as an
        # unbounded device read -> Xid/illegal-address -> the process dies
        # with NO python traceback (b006/b007 n2 rank7 resume fatal).
        # Host-side check turns that silent death into a loud error.
        if local_ids.numel() == 0:
            return
        mn, mx = torch.aminmax(local_ids)
        lo, hi = int(mn), int(mx)
        if lo < 0 or hi >= len(self.expert_ids):
            raise IndexError(
                f"expert row ids out of range: [{lo},{hi}] vs "
                f"{len(self.expert_ids)} local experts"
            )

    def ternary_rows(
        self,
        local_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return selected exact ternary rows regardless of source encoding."""
        local_ids = local_ids.to(device=self.device, dtype=torch.long)
        self._assert_row_ids(local_ids)
        if not self.has_compact_fp4_source:
            return self.t_up.index_select(0, local_ids), self.t_dn.index_select(0, local_ids)
        if self._ternary2_cache_is_source:
            from mesh.model.triton_ternary_native import (
                unpack_ternary_2bit_kmajor_rows,
            )

            assert self._ternary2_cache is not None
            packed_up, packed_dn = self._ternary2_cache
            if self._ternary2_source_on_host:
                return (
                    self._unpack_host_ternary2_rows(
                        packed_up,
                        local_ids,
                        (self.inter, self.d_in),
                    ),
                    self._unpack_host_ternary2_rows(
                        packed_dn,
                        local_ids,
                        (self.d_in, self.inter),
                    ),
                )
            return (
                unpack_ternary_2bit_kmajor_rows(
                    packed_up, local_ids, (self.inter, self.d_in)
                ),
                unpack_ternary_2bit_kmajor_rows(
                    packed_dn, local_ids, (self.d_in, self.inter)
                ),
            )
        if self._fp4_cache_is_source:
            from mesh.model.triton_ternary_native import unpack_ternary_e2m1_rows

            assert self._fp4_cache is not None
            fp4_up, fp4_dn, _fp4_up_t, _fp4_dn_t = self._fp4_cache
            return (
                unpack_ternary_e2m1_rows(fp4_up, local_ids, (self.inter, self.d_in)),
                unpack_ternary_e2m1_rows(fp4_dn, local_ids, (self.d_in, self.inter)),
            )
        if self._fp4_cutlass_cache_is_source:
            from mesh.model.triton_ternary_native import (
                unpack_ternary_e2m1_nmajor_rows,
            )

            assert self._fp4_cutlass_cache is not None
            fp4_up, fp4_dn, _fp4_up_t, _fp4_dn_t = self._fp4_cutlass_cache
            return (
                unpack_ternary_e2m1_nmajor_rows(
                    fp4_up, local_ids, (self.inter, self.d_in)
                ),
                unpack_ternary_e2m1_nmajor_rows(
                    fp4_dn, local_ids, (self.d_in, self.inter)
                ),
            )

        from mesh.model.triton_ternary_native import unpack_ternary_2bit_rows

        assert self._packed_source_up is not None and self._packed_source_dn is not None
        return (
            unpack_ternary_2bit_rows(
                self._packed_source_up,
                local_ids,
                (self.inter, self.d_in),
            ),
            unpack_ternary_2bit_rows(
                self._packed_source_dn,
                local_ids,
                (self.d_in, self.inter),
            ),
        )

    def ternary_projection_rows(
        self,
        local_ids: torch.Tensor,
        projection: str,
    ) -> torch.Tensor:
        """Return exact rows for one expert projection in any source mode."""
        if projection in {"up", "down"}:
            up, down = self.ternary_rows(local_ids)
            return up if projection == "up" else down
        if projection != "gate" or self.a_gate is None:
            raise ValueError(f"unknown or unavailable expert projection {projection!r}")
        local_ids = local_ids.to(device=self.device, dtype=torch.long)
        self._assert_row_ids(local_ids)
        if not self.has_compact_fp4_source:
            assert self.t_gate is not None
            return self.t_gate.index_select(0, local_ids)
        if self._ternary2_cache_is_source:
            from mesh.model.triton_ternary_native import (
                unpack_ternary_2bit_kmajor_rows,
            )

            assert self._ternary2_gate_cache is not None
            if self._ternary2_source_on_host:
                return self._unpack_host_ternary2_rows(
                    self._ternary2_gate_cache,
                    local_ids,
                    (self.inter, self.d_in),
                )
            return unpack_ternary_2bit_kmajor_rows(
                self._ternary2_gate_cache,
                local_ids,
                (self.inter, self.d_in),
            )
        if self._fp4_cache_is_source:
            from mesh.model.triton_ternary_native import unpack_ternary_e2m1_rows

            assert self._fp4_gate_cache is not None
            return unpack_ternary_e2m1_rows(
                self._fp4_gate_cache[0], local_ids, (self.inter, self.d_in)
            )
        if self._fp4_cutlass_cache_is_source:
            from mesh.model.triton_ternary_native import (
                unpack_ternary_e2m1_nmajor_rows,
            )

            assert self._fp4_cutlass_gate_cache is not None
            return unpack_ternary_e2m1_nmajor_rows(
                self._fp4_cutlass_gate_cache[0],
                local_ids,
                (self.inter, self.d_in),
            )

        from mesh.model.triton_ternary_native import unpack_ternary_2bit_rows

        assert self._packed_source_gate is not None
        return unpack_ternary_2bit_rows(
            self._packed_source_gate,
            local_ids,
            (self.inter, self.d_in),
        )

    def prepare_ternary_rows(
        self,
        local_ids: torch.Tensor,
        t_up_rows: torch.Tensor,
        t_dn_rows: torch.Tensor,
        t_gate_rows: torch.Tensor | None = None,
        *,
        stream: torch.cuda.Stream | None = None,
        record_event: bool = True,
    ) -> PreparedTernaryRows:
        """Prepare every resident encoding without mutating the active bank."""

        if stream is not None and self.device.type != "cuda":
            raise ValueError("a CUDA preparation stream requires a CUDA expert bank")
        if stream is not None:
            # Producer fence. The caller built these code rows on the compute
            # stream; CUDA streams are unordered, so without this the packing
            # kernels below can read them before they are written. Mirrors
            # SharedStagePool.stage_layer and OffloadBoundaryPipeline.submit.
            stream.wait_stream(torch.cuda.current_stream(self.device))
            for source in (t_up_rows, t_dn_rows, t_gate_rows):
                if source is not None and source.is_cuda:
                    # Allocator safety: these blocks belong to the compute
                    # stream but are consumed here, so they must not be
                    # recycled until the preparation stream is done with them.
                    source.record_stream(stream)
        stream_context = (
            torch.cuda.stream(stream)
            if stream is not None
            else contextlib.nullcontext()
        )
        with stream_context:
            if self._prepare_host_staging is not None and any(
                value is not None and value.device.type == "cpu" and not value.is_pinned()
                for value in (local_ids, t_up_rows, t_dn_rows, t_gate_rows)
            ):
                local_ids, t_up_rows, t_dn_rows, t_gate_rows = self._prepare_host_staging.upload([
                    ("ids", local_ids), ("up", t_up_rows), ("dn", t_dn_rows), ("gate", t_gate_rows),
                ])
            local_ids = local_ids.to(device=self.device, dtype=torch.long, non_blocking=self.pinned_host_staging)
            non_blocking = self.device.type == "cuda"
            up = t_up_rows.to(
                device=self.device, dtype=torch.int8, non_blocking=non_blocking
            ).contiguous()
            dn = t_dn_rows.to(
                device=self.device, dtype=torch.int8, non_blocking=non_blocking
            ).contiguous()
            gate = (
                t_gate_rows.to(
                    device=self.device,
                    dtype=torch.int8,
                    non_blocking=non_blocking,
                ).contiguous()
                if t_gate_rows is not None
                else None
            )
            if (self.a_gate is None) != (gate is None):
                raise ValueError("SwiGLU code updates must include the gate projection")
            if up.shape != (local_ids.numel(), self.inter, self.d_in):
                raise ValueError("prepared up-projection rows have the wrong shape")
            if dn.shape != (local_ids.numel(), self.d_in, self.inter):
                raise ValueError("prepared down-projection rows have the wrong shape")

            ternary2_up = ternary2_dn = ternary2_gate = None
            if self._ternary2_cache is not None:
                ternary2_up = self._pack_ternary2_kmajor(up)
                ternary2_dn = self._pack_ternary2_kmajor(dn)
                if gate is not None:
                    ternary2_gate = self._pack_ternary2_kmajor(gate)

            flat2_up = flat2_dn = flat2_gate = None
            if self._packed_source_up is not None:
                from mesh.model.triton_ternary_native import pack_ternary_2bit

                flat2_up = pack_ternary_2bit(up).view(up.shape[0], -1)
                flat2_dn = pack_ternary_2bit(dn).view(dn.shape[0], -1)
                if gate is not None:
                    flat2_gate = pack_ternary_2bit(gate).view(gate.shape[0], -1)

            fp4_up = fp4_dn = fp4_up_t = fp4_dn_t = None
            fp4_gate = fp4_gate_t = None
            if self._fp4_cache is not None:
                fp4_up = self._pack_fp4_kmajor(up)
                fp4_dn = self._pack_fp4_kmajor(dn)
                if not self._fp4_single_cache:
                    fp4_up_t = self._pack_fp4_kmajor(up.transpose(1, 2))
                    fp4_dn_t = self._pack_fp4_kmajor(dn.transpose(1, 2))
                if gate is not None:
                    fp4_gate = self._pack_fp4_kmajor(gate)
                    if not self._fp4_single_cache:
                        fp4_gate_t = self._pack_fp4_kmajor(gate.transpose(1, 2))

            cutlass_up = cutlass_dn = cutlass_up_t = cutlass_dn_t = None
            cutlass_gate = cutlass_gate_t = None
            if self._fp4_cutlass_cache is not None:
                cutlass_up = self._pack_fp4_nmajor(up)
                cutlass_dn = self._pack_fp4_nmajor(dn)
                cutlass_up_t = self._pack_fp4_nmajor(up.transpose(1, 2))
                cutlass_dn_t = self._pack_fp4_nmajor(dn.transpose(1, 2))
                if gate is not None:
                    cutlass_gate = self._pack_fp4_nmajor(gate)
                    cutlass_gate_t = self._pack_fp4_nmajor(gate.transpose(1, 2))

            cutlass_staged = None
            if self._fp4_cutlass_staged_cache:
                source = {"up": up, "down": dn, "gate": gate}
                cutlass_staged = {}
                for key in self._fp4_cutlass_staged_cache:
                    projection, transposed = key
                    tensor = source[projection]
                    if tensor is None:
                        raise RuntimeError(
                            f"missing {projection} rows for staged CUTLASS refresh"
                        )
                    if transposed:
                        tensor = tensor.transpose(1, 2)
                    cutlass_staged[key] = self._pack_fp4_nmajor_aligned(tensor)

            raw_up_t = raw_dn_t = raw_gate_t = None
            if self._t_cache is not None:
                raw_up_t = up.transpose(1, 2).contiguous()
                raw_dn_t = dn.transpose(1, 2).contiguous()
                if gate is not None:
                    raw_gate_t = gate.transpose(1, 2).contiguous()
            ready_event = None
            if record_event and self.device.type == "cuda":
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(self.device))
        return PreparedTernaryRows(
            local_ids=local_ids,
            raw_up=up,
            raw_dn=dn,
            raw_gate=gate,
            ternary2_up=ternary2_up,
            ternary2_dn=ternary2_dn,
            ternary2_gate=ternary2_gate,
            flat2_up=flat2_up,
            flat2_dn=flat2_dn,
            flat2_gate=flat2_gate,
            fp4_up=fp4_up,
            fp4_dn=fp4_dn,
            fp4_up_t=fp4_up_t,
            fp4_dn_t=fp4_dn_t,
            fp4_gate=fp4_gate,
            fp4_gate_t=fp4_gate_t,
            cutlass_up=cutlass_up,
            cutlass_dn=cutlass_dn,
            cutlass_up_t=cutlass_up_t,
            cutlass_dn_t=cutlass_dn_t,
            cutlass_gate=cutlass_gate,
            cutlass_gate_t=cutlass_gate_t,
            cutlass_staged=cutlass_staged,
            raw_up_t=raw_up_t,
            raw_dn_t=raw_dn_t,
            raw_gate_t=raw_gate_t,
            ready_event=ready_event,
            prepare_stream=stream,
        )

    @torch.no_grad()
    def commit_prepared_ternary_rows(
        self,
        prepared: PreparedTernaryRows,
        *,
        require_ready: bool = True,
    ) -> bool:
        """Install already-packed rows; return false instead of waiting."""

        if require_ready and not prepared.is_ready():
            return False
        if prepared.prepare_stream is not None:
            # Consumer fence. `is_ready()` only polls; the install below runs on
            # the compute stream and must be ordered after the preparation
            # stream even when the caller skipped the readiness check. The
            # record_stream pass keeps side-stream blocks alive until the
            # compute stream has finished copying out of them.
            current = torch.cuda.current_stream(self.device)
            if prepared.ready_event is not None:
                current.wait_event(prepared.ready_event)
            else:
                current.wait_stream(prepared.prepare_stream)
            for staged in prepared.tensors():
                if staged.is_cuda:
                    staged.record_stream(current)
        local_ids = prepared.local_ids
        up, dn, gate = prepared.raw_up, prepared.raw_dn, prepared.raw_gate
        if not self.has_compact_fp4_source:
            self.t_up.index_copy_(0, local_ids, up)
            self.t_dn.index_copy_(0, local_ids, dn)
            if gate is not None:
                assert self.t_gate is not None
                self.t_gate.index_copy_(0, local_ids, gate)
        elif self._packed_source_up is not None:
            assert self._packed_source_dn is not None
            assert prepared.flat2_up is not None and prepared.flat2_dn is not None
            self._packed_source_up.view(len(self.expert_ids), -1).index_copy_(
                0, local_ids, prepared.flat2_up
            )
            self._packed_source_dn.view(len(self.expert_ids), -1).index_copy_(
                0, local_ids, prepared.flat2_dn
            )
            if gate is not None:
                assert self._packed_source_gate is not None
                assert prepared.flat2_gate is not None
                self._packed_source_gate.view(len(self.expert_ids), -1).index_copy_(
                    0, local_ids, prepared.flat2_gate
                )

        if self._ternary2_cache is not None:
            packed_up, packed_dn = self._ternary2_cache
            assert prepared.ternary2_up is not None
            assert prepared.ternary2_dn is not None
            cache_ids = local_ids
            ternary2_up = prepared.ternary2_up
            ternary2_dn = prepared.ternary2_dn
            ternary2_gate = prepared.ternary2_gate
            if self._ternary2_source_on_host:
                cache_ids = local_ids.to(device="cpu", dtype=torch.long)
                ternary2_up = ternary2_up.to(device="cpu")
                ternary2_dn = ternary2_dn.to(device="cpu")
                ternary2_gate = (
                    ternary2_gate.to(device="cpu")
                    if ternary2_gate is not None
                    else None
                )
            packed_up.index_copy_(0, cache_ids, ternary2_up)
            packed_dn.index_copy_(0, cache_ids, ternary2_dn)
            if gate is not None:
                assert self._ternary2_gate_cache is not None
                assert ternary2_gate is not None
                self._ternary2_gate_cache.index_copy_(
                    0, cache_ids, ternary2_gate
                )
        if self._fp4_cache is not None:
            fp4_up, fp4_dn, fp4_up_t, fp4_dn_t = self._fp4_cache
            assert prepared.fp4_up is not None and prepared.fp4_dn is not None
            fp4_up.index_copy_(0, local_ids, prepared.fp4_up)
            fp4_dn.index_copy_(0, local_ids, prepared.fp4_dn)
            if not self._fp4_single_cache:
                assert prepared.fp4_up_t is not None
                assert prepared.fp4_dn_t is not None
                fp4_up_t.index_copy_(0, local_ids, prepared.fp4_up_t)
                fp4_dn_t.index_copy_(0, local_ids, prepared.fp4_dn_t)
            if gate is not None:
                assert self._fp4_gate_cache is not None
                assert prepared.fp4_gate is not None
                fp4_gate, fp4_gate_t = self._fp4_gate_cache
                fp4_gate.index_copy_(0, local_ids, prepared.fp4_gate)
                if not self._fp4_single_cache:
                    assert prepared.fp4_gate_t is not None
                    fp4_gate_t.index_copy_(0, local_ids, prepared.fp4_gate_t)
        if self._fp4_cutlass_cache is not None:
            cutlass_up, cutlass_dn, cutlass_up_t, cutlass_dn_t = (
                self._fp4_cutlass_cache
            )
            assert prepared.cutlass_up is not None
            assert prepared.cutlass_dn is not None
            assert prepared.cutlass_up_t is not None
            assert prepared.cutlass_dn_t is not None
            cutlass_up.index_copy_(0, local_ids, prepared.cutlass_up)
            cutlass_dn.index_copy_(0, local_ids, prepared.cutlass_dn)
            cutlass_up_t.index_copy_(0, local_ids, prepared.cutlass_up_t)
            cutlass_dn_t.index_copy_(0, local_ids, prepared.cutlass_dn_t)
            if gate is not None:
                assert self._fp4_cutlass_gate_cache is not None
                assert prepared.cutlass_gate is not None
                assert prepared.cutlass_gate_t is not None
                cutlass_gate, cutlass_gate_t = self._fp4_cutlass_gate_cache
                cutlass_gate.index_copy_(0, local_ids, prepared.cutlass_gate)
                cutlass_gate_t.index_copy_(0, local_ids, prepared.cutlass_gate_t)
        if self._fp4_cutlass_staged_cache:
            if prepared.cutlass_staged is None:
                raise RuntimeError("staged CUTLASS rows were not prepared")
            if prepared.cutlass_staged.keys() != self._fp4_cutlass_staged_cache.keys():
                raise RuntimeError("staged CUTLASS row cache policy changed at commit")
            for key, cache in self._fp4_cutlass_staged_cache.items():
                cache.index_copy_(0, local_ids, prepared.cutlass_staged[key])
        if self._t_cache is not None:
            assert prepared.raw_up_t is not None and prepared.raw_dn_t is not None
            self._t_cache[0].index_copy_(0, local_ids, prepared.raw_up_t)
            self._t_cache[1].index_copy_(0, local_ids, prepared.raw_dn_t)
            if gate is not None:
                assert self._t_gate_cache is not None
                assert prepared.raw_gate_t is not None
                self._t_gate_cache.index_copy_(0, local_ids, prepared.raw_gate_t)
        self._sparse_fp4_epoch += 1
        if self._w_cache is not None:
            w_up, w_dn = self._w_cache
            w_up.index_copy_(
                0,
                local_ids,
                up.float()
                .mul_(self.a_up.index_select(0, local_ids).reshape(local_ids.numel(), -1, 1))
                .to(w_up.dtype),
            )
            w_dn.index_copy_(
                0,
                local_ids,
                dn.float()
                .mul_(self.a_dn.index_select(0, local_ids).reshape(local_ids.numel(), -1, 1))
                .to(w_dn.dtype),
            )
        return True

    def update_ternary_rows(
        self,
        local_ids: torch.Tensor,
        t_up_rows: torch.Tensor,
        t_dn_rows: torch.Tensor,
        t_gate_rows: torch.Tensor | None = None,
    ) -> None:
        """Synchronous compatibility wrapper around prepare/commit."""

        prepared = self.prepare_ternary_rows(
            local_ids,
            t_up_rows,
            t_dn_rows,
            t_gate_rows,
            record_event=False,
        )
        committed = self.commit_prepared_ternary_rows(
            prepared,
            require_ready=False,
        )
        if not committed:
            raise RuntimeError("synchronous ternary row commit unexpectedly deferred")

    def prepare_native_transpose_only(self) -> None:
        """Build transpose caches without recursively requesting FP4 caches."""
        if self._t_cache is None:
            self._t_cache = (
                self.t_up.transpose(1, 2).contiguous(),
                self.t_dn.transpose(1, 2).contiguous(),
            )
            if self.t_gate is not None:
                self._t_gate_cache = self.t_gate.transpose(1, 2).contiguous()

    def fp4_stacks(
        self, *, transposed: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.prepare_fp4_caches()
        if self._fp4_cache is None and self._fp4_cutlass_cache is not None:
            cutlass_up, cutlass_dn, cutlass_up_t, cutlass_dn_t = (
                self._fp4_cutlass_cache
            )
            self._fp4_cache = (
                cutlass_up.transpose(1, 2).contiguous(),
                cutlass_dn.transpose(1, 2).contiguous(),
                cutlass_up_t.transpose(1, 2).contiguous(),
                cutlass_dn_t.transpose(1, 2).contiguous(),
            )
        assert self._fp4_cache is not None
        if transposed:
            return self._fp4_cache[2], self._fp4_cache[3]
        return self._fp4_cache[0], self._fp4_cache[1]

    def ternary2_stacks(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.prepare_ternary2_caches()
        assert self._ternary2_cache is not None
        return self._ternary2_cache

    def ternary2_projection_stack(self, projection: str) -> torch.Tensor:
        if projection in {"up", "down"}:
            up, down = self.ternary2_stacks()
            result = up if projection == "up" else down
            if result.device.type != "cuda":
                raise RuntimeError(
                    "host 2-bit source cannot execute on the token path; "
                    f"the staged CUTLASS {projection} cache is missing"
                )
            return result
        if projection != "gate" or self.a_gate is None:
            raise ValueError(f"unknown or unavailable expert projection {projection!r}")
        self.prepare_ternary2_caches()
        assert self._ternary2_gate_cache is not None
        if self._ternary2_gate_cache.device.type != "cuda":
            raise RuntimeError(
                "host 2-bit source cannot execute on the token path; "
                "the staged CUTLASS gate cache is missing"
            )
        return self._ternary2_gate_cache

    @property
    def staged_cutlass_2bit(self) -> bool:
        return (
            self.shared_cutlass_scratch is not None
            and os.environ.get("MESH_OFFLOAD_CUTLASS_STAGED_2BIT", "0") == "1"
            and os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
            == "fp8_fp4_2bit"
        )

    def cutlass_fp4_stacks(
        self, *, transposed: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.prepare_fp4_caches()
        if self._fp4_cutlass_cache is None:
            raise RuntimeError("CUTLASS FP4 caches were not prepared before source compaction")
        if transposed:
            up_t, dn_t = self._fp4_cutlass_cache[2], self._fp4_cutlass_cache[3]
            up_t._mesh_transposed_stack = True
            dn_t._mesh_transposed_stack = True
            return up_t, dn_t
        return self._fp4_cutlass_cache[0], self._fp4_cutlass_cache[1]

    def fp4_projection_stack(
        self, projection: str, *, transposed: bool = False
    ) -> torch.Tensor:
        if projection in {"up", "down"}:
            up, down = self.fp4_stacks(transposed=transposed)
            return up if projection == "up" else down
        if projection != "gate" or self.a_gate is None:
            raise ValueError(f"unknown or unavailable expert projection {projection!r}")
        self.prepare_fp4_caches()
        if self._fp4_gate_cache is None and self._fp4_cutlass_gate_cache is not None:
            forward, backward = self._fp4_cutlass_gate_cache
            self._fp4_gate_cache = (
                forward.transpose(1, 2).contiguous(),
                backward.transpose(1, 2).contiguous(),
            )
        assert self._fp4_gate_cache is not None
        return self._fp4_gate_cache[int(transposed)]

    def cutlass_fp4_projection_stack(
        self, projection: str, *, transposed: bool = False
    ) -> torch.Tensor:
        if self.staged_cutlass_2bit:
            cache = self._fp4_cutlass_staged_cache or {}
            cached = cache.get((projection, transposed))
            if (
                cached is not None
                and int(cached.shape[1]) % 128 == 0
                and (2 * int(cached.shape[2])) % 128 == 0
            ):
                if transposed:
                    cached._mesh_transposed_stack = True
                return cached
            source = self.ternary2_projection_stack(projection)
            if projection in {"up", "gate"}:
                n, k = self.inter, self.d_in
            elif projection == "down":
                n, k = self.d_in, self.inter
            else:
                raise ValueError(f"unknown expert projection {projection!r}")
            n = ((int(n) + 127) // 128) * 128
            k = ((int(k) + 127) // 128) * 128
            assert self.shared_cutlass_scratch is not None
            cache_key = (id(self), projection, transposed)
            prefetched = self.shared_cutlass_scratch.take_prefetched(cache_key)
            if prefetched is not None:
                return prefetched
            return self.shared_cutlass_scratch.expand(
                source,
                n=n,
                k=k,
                transposed=transposed,
            )
        if projection in {"up", "down"}:
            up, down = self.cutlass_fp4_stacks(transposed=transposed)
            return up if projection == "up" else down
        if projection != "gate" or self.a_gate is None:
            raise ValueError(f"unknown or unavailable expert projection {projection!r}")
        self.prepare_fp4_caches()
        if self._fp4_cutlass_gate_cache is None:
            raise RuntimeError("CUTLASS SwiGLU gate cache was not prepared")
        return self._fp4_cutlass_gate_cache[int(transposed)]

    def prefetch_cutlass_fp4_projection(
        self,
        projection: str,
        *,
        transposed: bool,
        avoid: torch.Tensor,
    ) -> bool:
        if not self.staged_cutlass_2bit:
            return False
        cache = self._fp4_cutlass_staged_cache or {}
        cached = cache.get((projection, transposed))
        if (
            cached is not None
            and int(cached.shape[1]) % 128 == 0
            and (2 * int(cached.shape[2])) % 128 == 0
        ):
            return False
        source = self.ternary2_projection_stack(projection)
        if projection in {"up", "gate"}:
            n, k = self.inter, self.d_in
        elif projection == "down":
            n, k = self.d_in, self.inter
        else:
            raise ValueError(f"unknown expert projection {projection!r}")
        n = ((int(n) + 127) // 128) * 128
        k = ((int(k) + 127) // 128) * 128
        assert self.shared_cutlass_scratch is not None
        return self.shared_cutlass_scratch.prefetch(
            source,
            cache_key=(id(self), projection, transposed),
            n=n,
            k=k,
            transposed=transposed,
            avoid=avoid,
        )

    def cutlass_weight_scales(self, n: int, k: int) -> torch.Tensor:
        key = (int(n), int(k))
        scales = self._cutlass_weight_scale_cache.get(key)
        if scales is None:
            from mesh.model.cutlass_grouped_expert import unit_mxfp4_weight_scales

            scales = unit_mxfp4_weight_scales(n, k, device=self.device)
            self._cutlass_weight_scale_cache[key] = scales
        return scales

    def transposed_ternary_stacks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous (up^T, down^T) int8 stacks for native dgrad."""
        if self._cache_native_transpose:
            self.prepare_native_caches()
            assert self._t_cache is not None
            return self._t_cache
        return self.t_up.transpose(1, 2).contiguous(), self.t_dn.transpose(1, 2).contiguous()

    def ternary_projection_stack(
        self, projection: str, *, transposed: bool = False
    ) -> torch.Tensor:
        if projection in {"up", "down"}:
            if transposed:
                up, down = self.transposed_ternary_stacks()
            else:
                up, down = self.t_up, self.t_dn
            return up if projection == "up" else down
        if projection != "gate" or self.a_gate is None:
            raise ValueError(f"unknown or unavailable expert projection {projection!r}")
        if not transposed:
            assert self.t_gate is not None
            return self.t_gate
        if self._cache_native_transpose:
            self.prepare_native_caches()
            assert self._t_gate_cache is not None
            return self._t_gate_cache
        assert self.t_gate is not None
        return self.t_gate.transpose(1, 2).contiguous()

    def refresh_dequant_rows(self, local_ids: list[int]) -> None:
        """Refresh cached dequant rows after in-place int8/alpha uploads."""
        if not local_ids:
            return
        idx = torch.tensor(local_ids, dtype=torch.long, device=self.device)
        if self.has_compact_fp4_source:
            # update_ternary_rows already refreshed all persistent FP4 caches.
            if self._w_cache is not None:
                raise RuntimeError("BF16 dequant cache is incompatible with compact FP4 source mode")
            return
        if self._t_cache is not None:
            t_up_t, t_dn_t = self._t_cache
            t_up_t[idx] = self.t_up[idx].transpose(1, 2)
            t_dn_t[idx] = self.t_dn[idx].transpose(1, 2)
        if self._fp4_cache is not None:
            fp4_up, fp4_dn, fp4_up_t, fp4_dn_t = self._fp4_cache
            fp4_up[idx] = self._pack_fp4_kmajor(self.t_up[idx])
            fp4_dn[idx] = self._pack_fp4_kmajor(self.t_dn[idx])
            if not self._fp4_single_cache:
                fp4_up_t[idx] = self._pack_fp4_kmajor(self.t_up[idx].transpose(1, 2))
                fp4_dn_t[idx] = self._pack_fp4_kmajor(self.t_dn[idx].transpose(1, 2))
        if self._fp4_cutlass_cache is not None:
            cutlass_up, cutlass_dn, cutlass_up_t, cutlass_dn_t = self._fp4_cutlass_cache
            cutlass_up[idx] = self._pack_fp4_nmajor(self.t_up[idx])
            cutlass_dn[idx] = self._pack_fp4_nmajor(self.t_dn[idx])
            cutlass_up_t[idx] = self._pack_fp4_nmajor(self.t_up[idx].transpose(1, 2))
            cutlass_dn_t[idx] = self._pack_fp4_nmajor(self.t_dn[idx].transpose(1, 2))
        if self._w_cache is None:
            return
        w_up, w_dn = self._w_cache
        w_up[idx] = (
            self.t_up[idx].to(torch.float32).mul_(self.a_up[idx].reshape(len(idx), -1, 1)).to(w_up.dtype)
        )
        w_dn[idx] = (
            self.t_dn[idx].to(torch.float32).mul_(self.a_dn[idx].reshape(len(idx), -1, 1)).to(w_dn.dtype)
        )

    def dequant_expert(self, local_id: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact bf16/bfXX ternary weights for one local expert (W_up, W_dn)."""
        if self.has_compact_fp4_source:
            idx = torch.tensor([local_id], dtype=torch.long, device=self.device)
            up, dn = self.ternary_rows(idx)
            return (
                up[0].to(torch.float32).mul(_row_scale_broadcast(self.a_up[local_id])).to(dtype),
                dn[0].to(torch.float32).mul(_row_scale_broadcast(self.a_dn[local_id])).to(dtype),
            )
        if self._w_cache is not None and self._w_cache[0].dtype == dtype:
            return self._w_cache[0][local_id], self._w_cache[1][local_id]
        w_up = self.t_up[local_id].to(torch.float32).mul(_row_scale_broadcast(self.a_up[local_id])).to(dtype)
        w_dn = self.t_dn[local_id].to(torch.float32).mul(_row_scale_broadcast(self.a_dn[local_id])).to(dtype)
        return w_up, w_dn


def _free_expert_parameters(layer, expert_ids: list[int]) -> int:
    """De-register expert weight Parameters so optimizers/DDP never see them.

    Returns the number of bytes freed from the parameter set.  Modules stay in
    place (names, calibration hooks) but their `weight` slots become None —
    every forward under offload routes through the int8 stacks instead.
    """
    freed = 0
    for eid in expert_ids:
        expert = layer.experts[eid]
        if expert is None:
            continue
        for proj_name in ("up_proj", "down_proj", "gate_proj"):
            proj = getattr(expert, proj_name, None)
            if proj is None:
                continue
            w = proj._parameters.get("weight")
            if w is not None:
                freed += w.numel() * w.element_size()
                proj._parameters["weight"] = None
    return freed


def resolve_accum_device(device: torch.device) -> torch.device:
    """MESH_OFFLOAD_ACCUM_DEVICE=auto|gpu|cpu (auto = GPU when CUDA)."""
    mode = os.environ.get("MESH_OFFLOAD_ACCUM_DEVICE", "auto").strip().lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "gpu":
        return device
    return device if device.type == "cuda" else torch.device("cpu")


@torch.no_grad()
def stage_model_keep_experts_cpu(model, moe_layers, device: torch.device) -> int:
    """MESH_OFFLOAD_CPU_INIT: move the whole model to `device` EXCEPT the
    routed-expert modules, which stay on CPU so install_expert_offload can
    quantize them in place.

    At 50B-shape (E=880 x 32 layers ~= 28k experts, ~50B params) the bf16
    expert stack is ~100GB — materializing it on a 95GB card before install
    frees anything is instant death.  With this staging the bf16 expert
    weights NEVER exist on the GPU: the backbone rides the card, the experts
    live on host RAM until install turns them into int8 stacks (uploaded) plus
    fp32 masters (kept on host).  Only the exact tensors install consumes
    (`layer.experts[eid]` params/buffers) are held back; router, LatentMoE
    projections, shared experts and the rest move to `device` as usual.

    Returns the number of routed-expert modules kept on CPU.  Moves are done
    param/buffer-wise in place (`.data = .data.to(device)`) so module
    registration and names are untouched.  On CPU targets it is a no-op move
    that still exercises the retention path (bit-identity reference)."""
    keep_ids: set[int] = set()
    n_experts = 0
    for layer in moe_layers:
        experts = getattr(layer, "experts", None)
        if experts is None:
            continue
        for e in experts:
            if e is None:
                continue
            n_experts += 1
            for p in e.parameters(recurse=True):
                keep_ids.add(id(p))
            for b in e.buffers(recurse=True):
                keep_ids.add(id(b))
    for p in model.parameters(recurse=True):
        if id(p) in keep_ids or p.device == device:
            continue
        p.data = p.data.to(device)
        if p.grad is not None:
            p.grad = p.grad.to(device)
    for b in model.buffers(recurse=True):
        if id(b) in keep_ids or b.device == device:
            continue
        b.data = b.data.to(device)
    if device.type == "cuda":
        # Hard guard: no routed-expert weight may be resident on the GPU.
        for layer in moe_layers:
            experts = getattr(layer, "experts", None)
            if experts is None:
                continue
            for e in experts:
                if e is None:
                    continue
                for p in e.parameters(recurse=True):
                    if p.device.type != "cpu":
                        raise RuntimeError(
                            "MESH_OFFLOAD_CPU_INIT: expert parameter landed on "
                            f"{p.device} — bf16 experts must never touch the GPU"
                        )
    return n_experts


def measure_offload_bandwidth(device: torch.device, mb: int = 64) -> tuple[float, float]:
    """Self-test: achieved D2H / H2D GB/s with a pinned probe.

    A silent pinning or bandwidth failure produced a 22.8s/step sink once —
    never again: install prints these, and callers warn loudly below 8GB/s.
    Call AFTER offload install (expert Parameters already freed) — the probe
    is transient (default 64MB device + 64MB pinned) and OOM-guarded.
    Returns (0, 0) off CUDA or when the probe cannot allocate."""
    if device.type != "cuda":
        return 0.0, 0.0
    try:
        n = mb * 1048576
        gpu = torch.empty(n, dtype=torch.uint8, device=device)
        host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        host.copy_(gpu, non_blocking=True)
        torch.cuda.synchronize(device)
        d2h = (n / max(1e-9, time.perf_counter() - t0)) / 1e9
        t0 = time.perf_counter()
        gpu.copy_(host, non_blocking=True)
        torch.cuda.synchronize(device)
        h2d = (n / max(1e-9, time.perf_counter() - t0)) / 1e9
        del gpu, host
        return d2h, h2d
    except (RuntimeError, torch.cuda.OutOfMemoryError):  # pragma: no cover
        return 0.0, 0.0


@torch.no_grad()
def install_expert_offload(
    layer,
    *,
    layer_key: str,
    expert_ids: list[int],
    device: torch.device,
    train_wgrads: bool = True,
    owned_lids: set[int] | None = None,
    accum_dtype: torch.dtype = torch.float32,
    need_step_buffers: bool = True,
    shared_stage: SharedStagePool | None = None,
    shared_cutlass_scratch: SharedCutlassFP4Scratch | None = None,
    accum_device: torch.device | str = "cpu",
) -> OffloadedExpertState:
    """Build int8+alpha GPU stacks + CPU fp32 masters, free bf16 Parameters.

    Must run BEFORE optimizer construction / DDP wrap. Two-matrix ReLU² is
    supported for every offload mode. Three-matrix SwiGLU is supported by the
    exact-base adapter-only path; ordinary full-weight offload still requires
    the two-matrix weight-gradient sink.

    owned_lids shards the HOST state (fp32 masters + CPU Adam) to this rank's
    ownership slice (DDP: eid % world == rank); the int8 GPU stacks always
    cover the full local expert set.  None = own everything (c-sweep mode).
    """
    # Build the optional native replay extension during model setup. Lazy
    # loading at the first FAA boundary makes ranks contend on compilation
    # and turns an otherwise short boundary into a multi-step straggler wave.
    if train_wgrads:
        preload_cpp_replay()
    if os.environ.get("MESH_OFFLOAD_CUTLASS_MXFP8", "0") == "1":
        from mesh.model.cutlass_grouped_expert import (
            preload_sm120_cutlass_extension,
        )

        preload_sm120_cutlass_extension()
    if os.environ.get("MESH_SPARSE_FP4", "0") == "1":
        if os.environ.get("MESH_TERNARY_24", "0") != "1":
            raise RuntimeError(
                "MESH_SPARSE_FP4=1 requires MESH_TERNARY_24=1 "
                "(pair-sparse bases; otherwise compress clips silently)"
            )
        from mesh.model.sparse_fp4_expert import preload_sparse_fp4_extension

        preload_sparse_fp4_extension()
    ids = sorted(int(e) for e in expert_ids)
    # Recovery path for lazy_expert_init: production callers historically
    # enumerate only non-None experts, so a FULLY deferred layer reaches
    # install with an EMPTY list -- recover the whole roster before
    # materializing, or the install raises "no experts present" for a layer
    # that is merely lazy (2026-08-23 burn-down: the comment promised this
    # recovery but the code only materialized the caller's filtered ids).
    # No-op when the layer was built eagerly.
    if hasattr(layer, "materialize_experts"):
        if not ids:
            ids = list(range(len(layer.experts)))
        layer.materialize_experts(ids)
    e0 = None
    for eid in ids:
        if layer.experts[eid] is not None:
            e0 = layer.experts[eid]
            break
    if e0 is None:
        raise RuntimeError(f"expert offload: no experts present for {layer_key}")
    use_swiglu = hasattr(e0, "gate_proj")
    if use_swiglu and train_wgrads:
        raise RuntimeError(
            "SwiGLU expert offload currently requires adapter-only training"
        )
    inter, d_in = e0.up_proj.weight.shape
    if os.environ.get("MESH_SPARSE_FP4", "0") == "1":
        from mesh.model.sparse_fp4_expert import prewarm_sparse_fp4_shapes

        # Up is (inter, d_in); down is (d_in, inter). Pad to the 128-aligned
        # CUTLASS stacks the sparse compressor actually sees.
        n_up = ((int(inter) + 127) // 128) * 128
        k_up = ((int(d_in) + 127) // 128) * 128
        n_dn = ((int(d_in) + 127) // 128) * 128
        k_dn = ((int(inter) + 127) // 128) * 128
        prewarm_sparse_fp4_shapes([(n_up, k_up), (n_dn, k_dn)])
    n_local = len(ids)
    owned_set = set(range(n_local)) if owned_lids is None else {int(x) for x in owned_lids}
    t_up = torch.empty(n_local, inter, d_in, dtype=torch.int8, device=device)
    t_dn = torch.empty(n_local, d_in, inter, dtype=torch.int8, device=device)
    from mesh.model.row_scales import enabled as row_scales_enabled
    canonical = getattr(e0.up_proj, "_canonical_export", None)
    row_scales = row_scales_enabled()
    if canonical is not None and (torch.as_tensor(canonical[1]).numel() > 1) != row_scales:
        # One scale format per generation (T2 review r2 N7): a canonical export
        # in the other format must not be broadcast into mixed-format banks.
        raise RuntimeError(
            "canonical expert export scale format differs from the sealed "
            f"MESH_TERNARY_ROW_SCALES={int(row_scales)}"
        )
    a_up = torch.empty((n_local, inter) if row_scales else (n_local,), dtype=torch.float32, device=device)
    a_dn = torch.empty((n_local, d_in) if row_scales else (n_local,), dtype=torch.float32, device=device)
    t_gate = (
        torch.empty(n_local, inter, d_in, dtype=torch.int8, device=device)
        if use_swiglu
        else None
    )
    a_gate = (
        torch.empty(n_local, dtype=torch.float32, device=device)
        if use_swiglu
        else None
    )
    pin = device.type == "cuda"
    master_device_policy = os.environ.get(
        "MESH_OFFLOAD_OWNER_MASTER_DEVICE",
        "cpu",
    ).strip().lower()
    if master_device_policy not in {"cpu", "gpu"}:
        raise ValueError("MESH_OFFLOAD_OWNER_MASTER_DEVICE must be cpu or gpu")
    master_device = device if master_device_policy == "gpu" else torch.device("cpu")
    masters_up: dict[int, torch.Tensor] = {}
    masters_dn: dict[int, torch.Tensor] = {}
    masters_gate: dict[int, torch.Tensor] = {}
    # Genesis codes: the SAME sealed format on every box and on the relays
    # that recreate genesis from the seed (T2 review I4).
    from mesh.model.row_scales import QuantizerFormat
    quantizer_format = QuantizerFormat.sealed()
    for lid, eid in enumerate(ids):
        expert = layer.experts[eid]
        w_up = expert.up_proj.weight.detach().float().cpu()
        w_dn = expert.down_proj.weight.detach().float().cpu()
        w_gate = (
            expert.gate_proj.weight.detach().float().cpu()
            if use_swiglu
            else None
        )
        tu, au = _ternary_quantize_master(w_up, quantizer_format)
        td, ad = _ternary_quantize_master(w_dn, quantizer_format)
        t_up[lid].copy_(tu.to(device), non_blocking=pin)
        t_dn[lid].copy_(td.to(device), non_blocking=pin)
        a_up[lid] = _install_alpha(au, a_up[lid])
        a_dn[lid] = _install_alpha(ad, a_dn[lid])
        if w_gate is not None:
            assert t_gate is not None and a_gate is not None
            tg, ag = _ternary_quantize_master(w_gate, quantizer_format)
            t_gate[lid].copy_(tg.to(device), non_blocking=pin)
            a_gate[lid] = ag
        if lid in owned_set:
            if master_device.type == "cuda":
                masters_up[lid] = w_up.to(master_device, non_blocking=True)
                masters_dn[lid] = w_dn.to(master_device, non_blocking=True)
            else:
                masters_up[lid] = w_up.pin_memory() if pin else w_up
                masters_dn[lid] = w_dn.pin_memory() if pin else w_dn
            if w_gate is not None:
                masters_gate[lid] = (
                    w_gate.to(master_device, non_blocking=True)
                    if master_device.type == "cuda"
                    else (w_gate.pin_memory() if pin else w_gate)
                )
        # Non-owned masters are transient: quantized into the stacks above,
        # then dropped — the owner rank holds the fp32 truth.
    state = OffloadedExpertState(
        layer_key=layer_key,
        expert_ids=ids,
        n_routed_experts=layer.n_routed_experts,
        t_up=t_up,
        t_dn=t_dn,
        a_up=a_up,
        a_dn=a_dn,
        masters_up=masters_up,
        masters_dn=masters_dn,
        t_gate=t_gate,
        a_gate=a_gate,
        masters_gate=masters_gate,
        train_wgrads=train_wgrads,
        owned_lids=owned_set,
        accum_dtype=accum_dtype,
        need_step_buffers=need_step_buffers,
        shared_stage=shared_stage,
        shared_cutlass_scratch=shared_cutlass_scratch,
        accum_device=accum_device,
    )
    state.freed_param_bytes = _free_expert_parameters(layer, ids)
    state.prepare_native_caches()
    layer._offload_state = state
    # The offloaded dispatch replaces the owned-weight-cache machinery; make
    # sure nothing stale survives.
    if hasattr(layer, "invalidate_owned_cache"):
        layer.invalidate_owned_cache()
    if hasattr(layer, "invalidate_ternary_cache"):
        layer.invalidate_ternary_cache()
    return state


def _install_alpha(alpha, slot: torch.Tensor):
    """One expert's scale(s) into its bank slot. A row bank ([out_rows]) holds
    fp16-canonical values expanded to fp32 (the checksum hashes fp16 bytes),
    so a scalar export broadcast into a row bank is rounded through fp16
    first (T2 review N2); a scalar bank takes the float as is."""
    value = torch.as_tensor(alpha, dtype=torch.float32, device=slot.device)
    if slot.ndim == 0:
        return value.reshape(())
    return value.reshape(-1).expand(slot.numel()).reshape_as(slot).half().float()


def _exact_ternary_codes(w: torch.Tensor, *, name: str) -> tuple[torch.Tensor, float]:
    """Codes and scale of an EXACTLY ternary tensor (values in {-a, 0, +a}).

    ``alpha = max|W|`` reproduces the tensor bit for bit (``codes * alpha ==
    W``), unlike the absmean rule of ``_ternary_quantize_master`` which, on an
    already-ternary input, returns ``a x (nonzero fraction)`` and would rescale
    every expert. A tensor that is not exactly ternary is refused: this path
    never re-quantizes."""
    w32 = w.detach().to(torch.float32)
    alpha = float(w32.abs().max()) if w32.numel() else 0.0
    if alpha == 0.0:
        return torch.zeros(w32.shape, dtype=torch.int8, device=w32.device), 1.0
    codes = torch.sign(w32).to(torch.int8)
    if not torch.equal(codes.to(torch.float32) * alpha, w32):
        raise RuntimeError(
            f"{name}: expert weight is not exactly ternary (a decoded relay export is; "
            "a trained bf16 expert needs install_expert_offload)"
        )
    return codes, alpha


def install_exact_ternary_offload(
    layer,
    *,
    layer_key: str,
    device: torch.device,
    expert_ids: list[int] | None = None,
) -> OffloadedExpertState:
    """INFERENCE-ONLY install from canonical export payloads or ternary weights.

    ``load_compact_export_direct`` stages codes, scales and BF16 carry factors
    on each projection: canonical FP32 scales with carry, historical BF16
    weight scales without carry. Without that payload, weights must be
    exactly ternary. Both build int8 codes + one scale per projection and the native
    caches selected by MESH_OFFLOAD_NATIVE_FORMAT (``fp8_fp4_2bit`` = the 2-bit
    packed execution source, int8 released) -- WITHOUT re-quantizing, without
    fp32 masters, window accumulators, step buffers or a staging pool: the
    forward dispatches through ``offloaded_routed_forward`` exactly like a
    training box, backward is never taken. The bf16 expert Parameters are
    de-registered (host memory returns once the caller drops its references).
    Two-matrix relu^2 experts only (the production expert shape)."""
    ids = sorted(
        int(e) for e in (expert_ids if expert_ids is not None else range(len(layer.experts)))
    )
    e0 = None
    for eid in ids:
        if layer.experts[eid] is not None:
            e0 = layer.experts[eid]
            break
    if e0 is None:
        raise RuntimeError(f"exact ternary offload: no experts present for {layer_key}")
    if hasattr(e0, "gate_proj"):
        raise RuntimeError("exact ternary offload supports two-matrix relu^2 experts only")
    inter, d_in = (int(x) for x in e0.up_proj.weight.shape)
    n_local = len(ids)
    t_up = torch.empty(n_local, inter, d_in, dtype=torch.int8, device=device)
    t_dn = torch.empty(n_local, d_in, inter, dtype=torch.int8, device=device)
    from mesh.model.row_scales import enabled as row_scales_enabled
    canonical = getattr(e0.up_proj, "_canonical_export", None)
    row_scales = row_scales_enabled() or (canonical is not None and torch.as_tensor(canonical[1]).numel() > 1)
    a_up = torch.empty((n_local, inter) if row_scales else (n_local,), dtype=torch.float32, device=device)
    a_dn = torch.empty((n_local, d_in) if row_scales else (n_local,), dtype=torch.float32, device=device)
    carry_rows = {"up": [], "down": []}
    for lid, eid in enumerate(ids):
        expert = layer.experts[eid]
        if expert is None:
            raise RuntimeError(f"exact ternary offload: expert {eid} of {layer_key} is missing")
        decoded = []
        for projection, module in (("up", expert.up_proj), ("down", expert.down_proj)):
            payload = getattr(module, "_canonical_export", None)
            if payload is None:
                codes, alpha = _exact_ternary_codes(module.weight, name=f"{layer_key}.expert{eid}.{projection}")
                factors = ()
            else:
                codes, alpha, factors = payload
            decoded.append((codes, alpha))
            carry_rows[projection].append(factors)
        (cu, au), (cd, ad) = decoded
        if tuple(cu.shape) != (inter, d_in) or tuple(cd.shape) != (d_in, inter):
            raise RuntimeError(f"exact ternary offload: expert {eid} of {layer_key} has a different shape")
        t_up[lid].copy_(cu.to(device))
        t_dn[lid].copy_(cd.to(device))
        a_up[lid] = _install_alpha(au, a_up[lid])
        a_dn[lid] = _install_alpha(ad, a_dn[lid])
    state = OffloadedExpertState(
        layer_key=layer_key,
        expert_ids=ids,
        n_routed_experts=layer.n_routed_experts,
        t_up=t_up,
        t_dn=t_dn,
        a_up=a_up,
        a_dn=a_dn,
        masters_up={},
        masters_dn={},
        train_wgrads=False,
        owned_lids=set(),
        accum_dtype=torch.bfloat16,
        need_step_buffers=False,
        shared_stage=None,
        shared_cutlass_scratch=None,
        accum_device=device,
        inference_only=True,
    )
    state.canonical_carry = {}
    for projection, rows in carry_rows.items():
        nonempty = [row for row in rows if row]
        if not nonempty:
            continue
        # A layer can contain old rank-zero heads alongside new carry heads.
        rank = max(a.shape[0] for a, b in nonempty)
        out_features, in_features = ((inter, d_in) if projection == "up" else (d_in, inter))
        a_stack = torch.zeros(n_local, rank, in_features, dtype=torch.bfloat16, device=device)
        b_stack = torch.zeros(n_local, out_features, rank, dtype=torch.bfloat16, device=device)
        for lid, factors in enumerate(rows):
            if factors:
                a, b = factors
                a_stack[lid, :a.shape[0]].copy_(a)
                b_stack[lid, :, :b.shape[1]].copy_(b)
        state.canonical_carry[projection] = (a_stack, b_stack)
    for eid in ids:
        for module in (layer.experts[eid].up_proj, layer.experts[eid].down_proj):
            if hasattr(module, "_canonical_export"):
                del module._canonical_export
    state.freed_param_bytes = _free_expert_parameters(layer, ids)
    state.prepare_native_caches()
    layer._offload_state = state
    if hasattr(layer, "invalidate_owned_cache"):
        layer.invalidate_owned_cache()
    if hasattr(layer, "invalidate_ternary_cache"):
        layer.invalidate_ternary_cache()
    return state


def resident_expert_bytes(state: OffloadedExpertState) -> int:
    """Device bytes the installed expert bank occupies: whichever weight
    source is live (int8 stacks, the 2-bit / FP4 execution caches) plus the
    per-expert scales and the id maps. Read-only; nothing is allocated."""
    seen: set[int] = set()
    total = 0

    def _add(t) -> None:
        nonlocal total
        if not torch.is_tensor(t) or t.device != state.device or t.data_ptr() in seen:
            return
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()

    for attr in ("t_up", "t_dn", "t_gate", "a_up", "a_dn", "a_gate", "g2l", "all_lids"):
        _add(getattr(state, attr, None))
    for attr in (
        "_ternary2_cache", "_ternary2_gate_cache", "_t_cache", "_t_gate_cache",
        "_fp4_cache", "_fp4_cutlass_cache", "_w_cache",
    ):
        value = getattr(state, attr, None)
        if isinstance(value, (tuple, list)):
            for t in value:
                _add(t)
        else:
            _add(value)
    for factors in getattr(state, "canonical_carry", {}).values():
        for t in factors:
            _add(t)
    staged = getattr(state, "_fp4_cutlass_staged_cache", None)
    if isinstance(staged, dict):
        for t in staged.values():
            _add(t)
    return total


# -- layout -------------------------------------------------------------------


def _build_flat_layout(
    x: torch.Tensor,
    a_leids: torch.Tensor,  # (n_assign,) LOCAL expert ids (>= 0)
    a_tids: torch.Tensor,  # (n_assign,) token ids
    m_align: int = 16,
    *,
    compact: bool = False,
    materialize_input: bool = True,
    fixed_active_lids: torch.Tensor | None = None,
):
    """Sort flat assignments by local expert.

    Native varlen kernels do not need tensor-core padding. In compact mode
    offsets address the tightly packed sorted assignments directly, avoiding
    the zero-fill/index-put/gather round trip paid by the padded BMM fallback.

    Returns None when there are no assignments, else:
      sorted_x (total_padded, d), active_lids (n_active,), offsets, counts,
      sorted_tids, sort_order (into the flat assignment arrays), total_padded.
    """
    if a_leids.numel() == 0:
        return None
    device = x.device
    sort_order = a_leids.argsort(stable=True)
    s_leids = a_leids[sort_order]
    s_tids = a_tids[sort_order]
    fixed_roster = fixed_active_lids is not None
    if fixed_roster:
        # The fixed production roster gives this histogram a static shape.
        # Avoid torch.bincount here because its CUDA implementation performs
        # a host sizing interaction and therefore cannot be captured in a
        # whole-microbatch CUDA graph.
        counts_all = torch.zeros(
            fixed_active_lids.numel(),
            dtype=torch.int64,
            device=device,
        )
        counts_all.scatter_add_(
            0,
            s_leids,
            torch.ones_like(s_leids, dtype=counts_all.dtype),
        )
        active_lids = fixed_active_lids
        counts = counts_all
    else:
        counts_all = torch.bincount(s_leids)
        active_lids = (counts_all > 0).nonzero(as_tuple=True)[0]
        counts = counts_all[active_lids]
    n_real = int(a_leids.numel())
    if compact:
        offsets = torch.zeros_like(counts)
        if offsets.numel() > 1:
            offsets[1:] = counts[:-1].cumsum(0)
        return (
            x[s_tids].contiguous() if materialize_input else x,
            active_lids,
            offsets,
            counts,
            s_tids,
            sort_order,
            None,
            n_real,
            n_real,
            0,
        )
    padded = ((counts + (m_align - 1)) // m_align) * m_align
    # ONE host sync for all layout scalars (was 3-4 separate .item() syncs per
    # layout x 32 layers x micros — a dominant hidden stall on CUDA).
    total_padded, n_real, max_count = (
        torch.stack((padded.sum(), counts.sum(), counts.max())).tolist()
        if device.type == "cuda"
        else (int(padded.sum()), int(counts.sum()), int(counts.max()))
    )
    total_padded, n_real, max_count = int(total_padded), int(n_real), int(max_count)
    offsets = torch.zeros_like(padded)
    if offsets.numel() > 1:
        offsets[1:] = padded[:-1].cumsum(0)
    real_rows = torch.repeat_interleave(offsets, counts) + (
        torch.arange(n_real, device=device)
        - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    )
    sorted_x = torch.zeros(total_padded, x.shape[1], dtype=x.dtype, device=device)
    sorted_x[real_rows] = x[s_tids]
    return (
        sorted_x,
        active_lids,
        offsets,
        counts,
        s_tids,
        sort_order,
        real_rows,
        total_padded,
        n_real,
        max_count,
    )


def _native_ok(x: torch.Tensor, inter: int, d_in: int) -> bool:
    if not x.is_cuda:
        return False
    if os.environ.get("MESH_EXPERT_OFFLOAD_NATIVE", "1") != "1":
        return False
    if d_in % 32 != 0 or inter % 32 != 0:
        return False
    try:
        from mesh.model.triton_ternary_native import (  # noqa: F401
            build_group_tile_map,
            grouped_ternary_gemm,
        )
    except Exception:  # noqa: BLE001
        return False
    return True


class _Padded3D:
    """Vectorized flat <-> [n_active, maxM, dim] mapping for the expert-sorted
    padded layout.  Costs ONE host sync (maxM) per construction; padding rows
    stay zero so batched bmms over the 3D view are exactly the per-expert
    sliced GEMMs they replace."""

    def __init__(
        self,
        offsets: torch.Tensor,
        counts: torch.Tensor,
        real_rows: torch.Tensor,
        total_padded: int,
        device: torch.device,
        *,
        n_real: int | None = None,
        max_count: int | None = None,
    ) -> None:
        n_active = int(offsets.numel())
        self.n_active = n_active
        self.offsets = offsets
        self.counts = counts
        # Prefer precomputed scalars (from the layout's single combined sync /
        # the autograd ctx cache) — zero extra host syncs on the hot path.
        if n_real is None:
            n_real = int(counts.sum())
        if max_count is None:
            max_count = int(counts.max()) if n_active else 0
        rep = torch.repeat_interleave(torch.arange(n_active, device=device), counts)
        within = torch.arange(n_real, device=device) - torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts
        )
        self.maxM = int(max_count)
        self.src = real_rows  # rows in the flat layout
        self.dst = rep * self.maxM + within  # rows in the 3D view

    def to3d(self, flat: torch.Tensor) -> torch.Tensor:
        dim = flat.shape[1]
        out = torch.zeros(self.n_active * self.maxM, dim, dtype=flat.dtype, device=flat.device)
        out[self.dst] = flat[self.src]
        return out.view(self.n_active, self.maxM, dim)

    def from3d(self, p3: torch.Tensor, flat_rows: int) -> torch.Tensor:
        dim = p3.shape[2]
        flat = torch.zeros(flat_rows, dim, dtype=p3.dtype, device=p3.device)
        flat[self.src] = p3.reshape(-1, dim)[self.dst]
        return flat


def batched_padded_wgrads(
    dy: torch.Tensor,
    h: torch.Tensor | None,
    g_up: torch.Tensor,
    sorted_x: torch.Tensor,
    pad3: _Padded3D | None,
    *,
    offsets: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    right_row_ids: torch.Tensor | None = None,
    chunk_bytes: int | None = None,
    accum_up: torch.Tensor | None = None,
    accum_dn: torch.Tensor | None = None,
    active_lids: torch.Tensor | None = None,
    h_is_up_pre: bool = False,
    g_up_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """All active experts' wgrads as chunked bmms over the padded 3D views.

    Replaces the per-expert `for i in range(n_active)` sliced-GEMM loop (the
    22k-launches/step hotspot) with 2 bmms (+4 scatters) per layer.  Chunked
    over experts when the transient 3D views would exceed `chunk_bytes`
    (MESH_OFFLOAD_WGRAD_CHUNK_MB, default 512) — chunking slices the SAME 3D
    tensors, so results are bit-identical.
    """
    if os.environ.get("MESH_OFFLOAD_TRITON_WGRAD", "0") == "1" and dy.is_cuda:
        from mesh.model.triton_ternary_native import grouped_wgrad

        if offsets is None or counts is None:
            if pad3 is None:
                raise ValueError("grouped wgrad requires offsets/counts or a padded layout")
            offsets, counts = pad3.offsets, pad3.counts
        direct_accum = accum_up is not None or accum_dn is not None
        if direct_accum and (accum_up is None or accum_dn is None or active_lids is None):
            raise ValueError("direct grouped wgrad accumulation requires both targets and active ids")
        dW_up = grouped_wgrad(
            g_up.to(torch.bfloat16),
            sorted_x.to(torch.bfloat16),
            offsets,
            counts,
            right_row_ids=right_row_ids,
            left_relu2_grad_gate=g_up_gate,
            out=accum_up,
            expert_ids=active_lids,
        )
        if h is None:
            raise ValueError("grouped down wgrad requires h or saved up_pre")
        dW_dn = grouped_wgrad(
            dy.to(torch.bfloat16),
            h.to(torch.bfloat16),
            offsets,
            counts,
            right_relu2=h_is_up_pre,
            out=accum_dn,
            expert_ids=active_lids,
        )
        return (None, None) if direct_accum else (dW_up, dW_dn)
    if pad3 is None:
        raise ValueError("padded BMM wgrad requires a padded layout")
    if g_up_gate is not None:
        g_up = (
            g_up.to(torch.float32)
            * (2.0 * torch.relu(g_up_gate).to(torch.float32))
        ).to(torch.bfloat16)
    if right_row_ids is not None:
        raise ValueError("indexed right-hand rows require Triton grouped wgrad")
    if h is None:
        raise ValueError("padded down wgrad requires h")
    if h_is_up_pre:
        h = torch.relu(h) ** 2
    dy3 = pad3.to3d(dy.to(torch.bfloat16))
    h3 = pad3.to3d(h.to(torch.bfloat16))
    g3 = pad3.to3d(g_up.to(torch.bfloat16))
    x3 = pad3.to3d(sorted_x.to(torch.bfloat16))
    n_active = pad3.n_active
    if chunk_bytes is None:
        chunk_bytes = (
            int(os.environ.get("MESH_OFFLOAD_WGRAD_CHUNK_MB", "512") or 512) * 1048576
        )
    row_bytes = pad3.maxM * max(dy3.shape[2], x3.shape[2]) * 2
    chunk_n = max(1, min(n_active, chunk_bytes // max(1, row_bytes)))
    dW_dn_parts = []
    dW_up_parts = []
    for s in range(0, n_active, chunk_n):
        e = min(n_active, s + chunk_n)
        dW_dn_parts.append(torch.bmm(dy3[s:e].transpose(1, 2), h3[s:e]))
        dW_up_parts.append(torch.bmm(g3[s:e].transpose(1, 2), x3[s:e]))
    return torch.cat(dW_up_parts, dim=0), torch.cat(dW_dn_parts, dim=0)


_TileMap = (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]
)


def _unpack_tile_map(tile_map: _TileMap):
    if len(tile_map) == 4:
        te, tr0, trr, ntiles = tile_map
        return te, tr0, trr, ntiles, None
    active, offsets, counts, tile_ends, ntiles = tile_map
    return active, offsets, counts, ntiles, (active, offsets, counts, tile_ends)


def _use_cutlass_grouped_experts(
    state: OffloadedExpertState, active_lids: torch.Tensor
) -> bool:
    native_format = os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
    supported_weight_source = native_format == "fp8_fp4" or (
        native_format == "fp8_fp4_2bit" and state.staged_cutlass_2bit
    )
    return (
        os.environ.get("MESH_OFFLOAD_CUTLASS_MXFP8", "0") == "1"
        and supported_weight_source
        and os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8") == "mxfp8"
        and os.environ.get("MESH_OFFLOAD_FIXED_EXPERT_ROSTER", "0") == "1"
        and int(active_lids.numel()) == len(state.expert_ids)
    )


def _sparse_fp4_wanted() -> bool:
    return (
        os.environ.get("MESH_SPARSE_FP4", "0") == "1"
        and os.environ.get("MESH_TERNARY_24", "0") == "1"
    )


def _sparse_fp4_blob_key(projection: str, *, transposed: bool) -> str | None:
    """cuSPARSELt 2:4 is legal only on the fwd k-contraction (2:4 lives on K)."""
    if transposed or projection not in {"up", "down", "gate"}:
        return None
    return projection


def _sparse_fp4_fwd_eligible(
    packed_weights: torch.Tensor,
    *,
    relu2: bool,
    relu2_grad_gate: torch.Tensor | None,
    materialized_transform_out: torch.Tensor | None,
    lora_live_coordinates: torch.Tensor | None,
    sparse_blob_key: str | None,
) -> bool:
    """Fwd k-contraction only. Dgrad/transposed/fused relu2 stay dense.

    Rank-R LoRA is *not* a veto: the frozen 2:4 base runs sparse, then the
    already-computed coordinate slabs are added as a tiny BF16 correction.
    ``lora_live_coordinates`` is accepted so callers can pass the slabs
    through; fused relu2 / dgrad still force the dense CUTLASS path.
    """
    del lora_live_coordinates  # applied after the sparse GEMM, not here
    return _sparse_fp4_skip_reason(
        packed_weights,
        relu2=relu2,
        relu2_grad_gate=relu2_grad_gate,
        materialized_transform_out=materialized_transform_out,
        sparse_blob_key=sparse_blob_key,
    ) is None


def _sparse_fp4_skip_reason(
    packed_weights: torch.Tensor,
    *,
    relu2: bool,
    relu2_grad_gate: torch.Tensor | None,
    materialized_transform_out: torch.Tensor | None,
    sparse_blob_key: str | None,
) -> str | None:
    if not _sparse_fp4_wanted():
        return "not_wanted"
    if not sparse_blob_key:
        return "no_blob_key"
    if relu2:
        return "relu2"
    if relu2_grad_gate is not None:
        return "relu2_grad_gate"
    if materialized_transform_out is not None:
        return "materialized_transform"
    if getattr(packed_weights, "_mesh_transposed_stack", False):
        return "transposed"
    if packed_weights.dim() != 3 or packed_weights.dtype != torch.uint8:
        return f"packed_{packed_weights.dtype}_{packed_weights.dim()}d"
    if int(packed_weights.shape[1]) % 128:
        return f"n_align_{int(packed_weights.shape[1])}"
    if (2 * int(packed_weights.shape[2])) % 128:
        return f"k_align_{2 * int(packed_weights.shape[2])}"
    return None


def _apply_grouped_lora_correction(
    y: torch.Tensor,
    live_coordinates: torch.Tensor,
    anchor_coordinates: torch.Tensor,
    second_live: torch.Tensor,
    second_anchor: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale: float,
    transposed: bool,
) -> torch.Tensor:
    """``y += scale * (U_live @ B_live^T - U_anchor @ B_anchor^T)`` per expert.

    Matches the fused CUTLASS LoRA epilogue algebra so the sparse-FP4 base
    path can keep rank-R ReLoRA without a fused sparse epilogue. ``second_*``
    is ``[E, N, R]`` when ``transposed`` is False and ``[E, R, N]`` when True.
    """
    off = offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    cnt = counts.detach().to(device="cpu", dtype=torch.int64).tolist()
    alpha = float(scale)
    n_out = int(y.shape[1])
    rows = int(y.shape[0])
    second_live = second_live.contiguous()
    second_anchor = second_anchor.contiguous()
    live_coordinates = live_coordinates.contiguous()
    anchor_coordinates = anchor_coordinates.contiguous()
    for e, (o, c) in enumerate(zip(off, cnt)):
        if c <= 0:
            continue
        if o < 0 or o + c > rows:
            raise ValueError(
                f"lora correction window [{o}, {o + c}) exceeds y rows {rows}"
            )
        u_live = live_coordinates[o : o + c]
        u_anchor = anchor_coordinates[o : o + c]
        b_live = second_live[e] if transposed else second_live[e].transpose(0, 1)
        b_anchor = (
            second_anchor[e] if transposed else second_anchor[e].transpose(0, 1)
        )
        if int(b_live.shape[0]) != int(u_live.shape[1]) or int(b_live.shape[1]) != n_out:
            raise ValueError(
                "lora correction factor shape "
                f"{tuple(b_live.shape)} vs U {tuple(u_live.shape)} yN={n_out}"
            )
        y[o : o + c].addmm_(u_live, b_live, beta=1.0, alpha=alpha)
        y[o : o + c].addmm_(u_anchor, b_anchor, beta=1.0, alpha=-alpha)
    return y


_SPARSE_FP4_LOGGED = False
_SPARSE_FP4_SKIP_LOGGED: set[str] = set()


def _sparse_fp4_grouped_gemm(
    state: OffloadedExpertState,
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    blob_key: str,
) -> torch.Tensor:
    """cuSPARSELt 2:4 NVFP4 grouped fwd using fold-stable compressed slots."""
    from mesh.model.sparse_fp4_expert import (
        refill_e2m1_slots,
        sparse_fp4_grouped_linear,
    )

    global _SPARSE_FP4_LOGGED
    physical_k = 2 * int(packed_weights.shape[2])
    logical_k = int(x.shape[-1])
    if physical_k < logical_k or physical_k % 128:
        raise ValueError(
            "sparse-fp4 packed K does not cover the activation: "
            f"physical_k={physical_k} logical_k={logical_k}"
        )
    if physical_k != logical_k:
        x = torch.nn.functional.pad(x, (0, physical_k - logical_k))
    epoch = int(getattr(state, "_sparse_fp4_epoch", 0))
    slots_map = state._sparse_fp4_slots
    hit = slots_map.get(blob_key)
    if hit is None or hit[0] != epoch:
        blobs = refill_e2m1_slots(
            hit[1] if hit is not None else [],
            packed_weights,
            physical_k,
        )
        slots_map[blob_key] = (epoch, blobs)
    else:
        blobs = hit[1]
    if not _SPARSE_FP4_LOGGED:
        _SPARSE_FP4_LOGGED = True
        print(
            "sparse_fp4_offload=enabled "
            f"experts={int(packed_weights.shape[0])} "
            f"n={int(packed_weights.shape[1])} k={physical_k} "
            f"key={blob_key}",
            flush=True,
        )
    y = sparse_fp4_grouped_linear(
        x,
        packed_weights,
        alphas,
        offsets,
        counts,
        output_features=int(packed_weights.shape[1]),
        compressed_blobs=blobs,
    )
    if int(packed_weights.shape[1]) != int(output_features):
        y = y[:, : int(output_features)].contiguous()
    return y


def _cutlass_grouped_gemm(
    state: OffloadedExpertState,
    x: torch.Tensor,
    packed_weights: torch.Tensor,
    alphas: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    output_features: int,
    row_ids: torch.Tensor | None = None,
    relu2: bool = False,
    relu2_grad_gate: torch.Tensor | None = None,
    materialized_transform_out: torch.Tensor | None = None,
    max_rows_per_group: int | None = None,
    precomputed_quant: tuple | None = None,
    lora_live_coordinates: torch.Tensor | None = None,
    lora_anchor_coordinates: torch.Tensor | None = None,
    lora_second_live: torch.Tensor | None = None,
    lora_second_anchor: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    lora_transposed: bool = False,
    sparse_blob_key: str | None = None,
    input_column_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    from mesh.model.cutlass_grouped_expert import grouped_mxfp8_fp4_forward

    physical_output_features = int(packed_weights.shape[1])
    physical_input_features = 2 * int(packed_weights.shape[2])
    logical_input_features = int(x.shape[-1])
    if _sparse_fp4_wanted():
        skip = _sparse_fp4_skip_reason(
            packed_weights,
            relu2=relu2,
            relu2_grad_gate=relu2_grad_gate,
            materialized_transform_out=materialized_transform_out,
            sparse_blob_key=sparse_blob_key,
        )
        if skip is None:
            gemm_x = x
            if row_ids is not None:
                # Production ReLoRA keeps the token-major activation and
                # passes CUTLASS an index vector. cuSPARSELt grouped-direct
                # / padded paths index ``x`` with offsets/counts, so gather
                # onto the grouped-row layout first (ae21 IMA: window
                # [3954, 4426) vs x.rows=4096).
                gemm_x = x[row_ids].contiguous()
            y = _sparse_fp4_grouped_gemm(
                state,
                gemm_x,
                packed_weights,
                alphas,
                offsets,
                counts,
                output_features=int(output_features),
                blob_key=str(sparse_blob_key),
            )
            if lora_live_coordinates is not None:
                assert lora_anchor_coordinates is not None
                assert lora_second_live is not None and lora_second_anchor is not None
                y = _apply_grouped_lora_correction(
                    y,
                    lora_live_coordinates,
                    lora_anchor_coordinates,
                    lora_second_live,
                    lora_second_anchor,
                    offsets,
                    counts,
                    scale=float(lora_scale),
                    transposed=bool(lora_transposed),
                )
            return y
        if skip not in _SPARSE_FP4_SKIP_LOGGED:
            _SPARSE_FP4_SKIP_LOGGED.add(skip)
            print(
                "sparse_fp4_offload=skipped "
                f"reason={skip} key={sparse_blob_key!r} "
                f"shape={tuple(packed_weights.shape)} "
                f"dtype={packed_weights.dtype}",
                flush=True,
            )
    if (
        physical_output_features < int(output_features)
        or physical_input_features < logical_input_features
        or physical_output_features % 128
        or physical_input_features % 128
    ):
        raise ValueError(
            "CUTLASS packed weight does not cover the logical projection: "
            f"physical={physical_output_features}x{physical_input_features} "
            f"logical={int(output_features)}x{logical_input_features}"
        )
    padded_input = physical_input_features != logical_input_features
    if input_column_scales is not None and _sparse_fp4_wanted():
        raise ValueError("input column scales are not supported on the sparse FP4 path")
    if padded_input:
        x = torch.nn.functional.pad(
            x,
            (0, physical_input_features - logical_input_features),
        )
        if relu2_grad_gate is not None:
            relu2_grad_gate = torch.nn.functional.pad(
                relu2_grad_gate,
                (0, physical_input_features - logical_input_features),
            )
        if input_column_scales is not None:
            input_column_scales = torch.nn.functional.pad(
                input_column_scales,
                (0, physical_input_features - logical_input_features),
            )
    transform_out = materialized_transform_out
    if materialized_transform_out is not None and padded_input:
        transform_out = torch.empty_like(x)
    requested_max_rows = int(
        os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")
    )
    max_rows = requested_max_rows
    if (
        max_rows_per_group is not None
        and os.environ.get("MESH_CUTLASS_AUTO_GROW_ROWS", "0") == "1"
    ):
        max_rows = max(
            requested_max_rows,
            ((int(max_rows_per_group) + 127) // 128) * 128,
        )
    weight_scales = state.cutlass_weight_scales(
        physical_output_features,
        physical_input_features,
    )
    if lora_live_coordinates is not None:
        # The fused epilogue adds ``scale * (U_live B_live^T - U_anchor
        # B_anchor^T)`` to every one of the ``physical_output_features``
        # columns it writes, so a padded projection would need a padded second
        # factor as well. Fail closed rather than corrupt the pad columns that
        # the caller is about to crop away.
        if physical_output_features != int(output_features):
            raise ValueError(
                "the fused CUTLASS LoRA epilogue requires an unpadded output: "
                f"physical={physical_output_features} "
                f"logical={int(output_features)}"
            )
        assert lora_anchor_coordinates is not None
        assert lora_second_live is not None and lora_second_anchor is not None
    if precomputed_quant is not None:
        # The fused coordinate/quantizer kernel already produced the CUTLASS
        # operand bytes and swizzled scales for exactly this activation.
        from mesh.model.cutlass_grouped_expert import (
            _safe_group_row_capacity,
            grouped_mxfp8_fp4_forward_quantized,
        )

        quantized, swizzled_scales, quant_max_rows = precomputed_quant
        expected_max_rows = _safe_group_row_capacity(
            int(max_rows_per_group)
            if max_rows_per_group is not None
            else int(quantized.shape[0]),
            max_rows,
        )
        if int(quant_max_rows) != int(expected_max_rows):
            raise ValueError(
                "precomputed MXFP8 activations use a different group row "
                "capacity than this GEMM"
            )
        if padded_input or transform_out is not None or input_column_scales is not None:
            raise ValueError(
                "precomputed MXFP8 activations support neither a padded "
                "input, a materialized transform nor input column scales"
            )
        quantized_common = dict(
            output_features=physical_output_features,
            max_rows_per_group=int(quant_max_rows),
            weight_scales=weight_scales,
            zero_unwritten_rows=False,
            ragged_scales=(
                os.environ.get("MESH_CUTLASS_RAGGED_SCALES", "0") == "1"
            ),
        )
        if lora_live_coordinates is None:
            result = grouped_mxfp8_fp4_forward_quantized(
                quantized,
                swizzled_scales,
                packed_weights,
                alphas,
                offsets,
                counts,
                **quantized_common,
            )
        else:
            # BOTH optimizations composed: one Triton kernel produced the
            # operand bytes, the swizzled scales AND the coordinate slabs, and
            # this single GEMM consumes all of them.
            from mesh.model.cutlass_grouped_expert_lora import (
                grouped_mxfp8_fp4_lora_forward_quantized,
            )

            result = grouped_mxfp8_fp4_lora_forward_quantized(
                quantized,
                swizzled_scales,
                packed_weights,
                alphas,
                offsets,
                counts,
                lora_live_coordinates,
                lora_anchor_coordinates,
                lora_second_live,
                lora_second_anchor,
                lora_scale=lora_scale,
                lora_transposed=lora_transposed,
                **quantized_common,
            )
    else:
        common = dict(
            output_features=physical_output_features,
            max_rows_per_group=max_rows,
            weight_scales=weight_scales,
            row_ids=row_ids,
            relu2=relu2,
            relu2_grad_gate=relu2_grad_gate,
            materialized_transform_out=transform_out,
            proven_max_rows_per_group=max_rows_per_group,
            column_scales=input_column_scales,
        )
        if lora_live_coordinates is None:
            result = grouped_mxfp8_fp4_forward(
                x,
                packed_weights,
                alphas,
                offsets,
                counts,
                **common,
            )
        else:
            from mesh.model.cutlass_grouped_expert_lora import (
                grouped_mxfp8_fp4_lora_forward,
            )

            result = grouped_mxfp8_fp4_lora_forward(
                x,
                packed_weights,
                alphas,
                offsets,
                counts,
                lora_live_coordinates,
                lora_anchor_coordinates,
                lora_second_live,
                lora_second_anchor,
                lora_scale=lora_scale,
                lora_transposed=lora_transposed,
                **common,
            )
    if transform_out is not materialized_transform_out:
        assert transform_out is not None and materialized_transform_out is not None
        materialized_transform_out.copy_(
            transform_out[:, :logical_input_features]
        )
    if physical_output_features != int(output_features):
        result = result[:, : int(output_features)].contiguous()
    return result


def _check_cutlass_group_capacity(
    state: OffloadedExpertState,
    active_lids: torch.Tensor,
    counts: torch.Tensor,
    proven_max_rows: int,
) -> None:
    """Fail before CUTLASS scale segments can overlap.

    The SM120 block-scale layout reserves a fixed row capacity per expert.
    Exceeding that capacity otherwise writes scale bytes into the following
    expert's segment while all GEMM problem shapes still look valid.
    """
    if os.environ.get("MESH_CUTLASS_COUNT_AUDIT", "0") == "1":
        state.cutlass_max_count = max(
            state.cutlass_max_count,
            int(counts.max().item()) if counts.numel() else 0,
        )
    if not _use_cutlass_grouped_experts(state, active_lids):
        return
    requested_rows = int(
        os.environ.get("MESH_CUTLASS_MAX_ROWS_PER_GROUP", "8192")
    )
    max_rows = requested_rows
    if os.environ.get("MESH_CUTLASS_AUTO_GROW_ROWS", "0") == "1":
        max_rows = max(
            requested_rows,
            ((int(proven_max_rows) + 127) // 128) * 128,
        )
    fits = torch.all(counts <= max_rows)
    if hasattr(torch, "_assert_async"):
        torch._assert_async(
            fits,
            f"CUTLASS expert row count exceeds fixed scale capacity {max_rows}",
        )
    elif not bool(fits.item()):
        raise RuntimeError(
            f"CUTLASS expert row count exceeds fixed scale capacity {max_rows}"
        )


def _grouped_forward(
    state: OffloadedExpertState,
    sorted_x: torch.Tensor,
    active_lids: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    native: bool,
    compact: bool = False,
    pad3: "_Padded3D | None" = None,
    tile_map: _TileMap | None = None,
    scatter: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    input_row_ids: torch.Tensor | None = None,
    saved_up_pre: torch.Tensor | None = None,
    return_unscattered: bool = False,
    fuse_relu2_quant: bool = False,
    max_rows_per_group: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(up_pre, activated, y) on the expert-sorted layout."""
    carry = getattr(state, "canonical_carry", {})
    if native and carry:
        # Use the training projection kernels and grouped BF16 small matmuls.
        # Carry must precede ReLU2 and routing/scatter, including indirect input.
        from mesh.model.federated_relora import _base_grouped_linear, _lora_grouped_linear
        from mesh.model.triton_ternary_native import build_group_tile_map, grouped_tile_config

        if tile_map is None:
            tile_map = build_group_tile_map(offsets, counts, active_lids, block_m=grouped_tile_config()[0])

        def project(x, projection, row_ids=None):
            base = _base_grouped_linear(
                state, x, offsets, counts, tile_map, projection=projection,
                transposed=False, max_rows_per_group=max_rows_per_group or x.shape[0],
                source_row_ids=row_ids,
            )
            if projection in carry:
                a, b = carry[projection]
                coordinates = _lora_grouped_linear(x, a, tile_map, source_row_ids=row_ids)
                base.add_(_lora_grouped_linear(coordinates, b, tile_map))
            return base

        up_pre = saved_up_pre if saved_up_pre is not None else project(sorted_x, "up", input_row_ids)
        h = torch.relu(up_pre) ** 2
        y = project(h, "down")
        if scatter is not None:
            scatter_out, scatter_tids, scatter_weights = scatter
            scatter_out.index_add_(0, scatter_tids, (y * scatter_weights[:, None].to(y.dtype)).to(scatter_out.dtype))
            if not return_unscattered:
                y = None
        return up_pre, h, y
    if native and compact and _use_cutlass_grouped_experts(state, active_lids):
        if saved_up_pre is None:
            packed_up = state.cutlass_fp4_projection_stack("up")
            up_pre = _cutlass_grouped_gemm(
                state,
                sorted_x.contiguous(),
                packed_up,
                state.a_up,
                offsets,
                counts,
                output_features=state.inter,
                row_ids=input_row_ids,
                max_rows_per_group=max_rows_per_group,
                sparse_blob_key="up",
            )
        else:
            up_pre = saved_up_pre
        if (
            fuse_relu2_quant
            and os.environ.get("MESH_CUTLASS_FUSED_RELU2_QUANT", "1") == "1"
            and not _sparse_fp4_wanted()
        ):
            # No-recompute backward saves up_pre, not h. Quantize ReLU2
            # directly and avoid materializing the transient BF16 activation.
            # Sparse-FP4 has no fused relu2 epilogue; unfuse so the down
            # projection's fwd also runs sparse (2/3 of expert GEMM work).
            h = up_pre
            packed_dn = state.cutlass_fp4_projection_stack("down")
            y = _cutlass_grouped_gemm(
                state,
                up_pre,
                packed_dn,
                state.a_dn,
                offsets,
                counts,
                output_features=state.d_in,
                relu2=True,
                max_rows_per_group=max_rows_per_group,
            )
        else:
            h = torch.relu(up_pre) ** 2
            packed_dn = state.cutlass_fp4_projection_stack("down")
            y = _cutlass_grouped_gemm(
                state,
                h.contiguous(),
                packed_dn,
                state.a_dn,
                offsets,
                counts,
                output_features=state.d_in,
                max_rows_per_group=max_rows_per_group,
                sparse_blob_key="down",
            )
        if scatter is not None:
            scatter_out, scatter_tids, scatter_weights = scatter
            if os.environ.get("MESH_CUTLASS_TILED_SCATTER", "0") == "1":
                from mesh.model.triton_ternary_native import (
                    build_group_tile_map,
                    grouped_scatter,
                    grouped_tile_config,
                )

                if tile_map is None:
                    tile_map = build_group_tile_map(
                        offsets,
                        counts,
                        active_lids,
                        block_m=grouped_tile_config()[0],
                    )
                _te, _tr0, _trr, ntiles, direct_map = _unpack_tile_map(tile_map)
                grouped_scatter(
                    y,
                    scatter_out,
                    scatter_tids,
                    direct_map,
                    ntiles,
                    scatter_weights=scatter_weights,
                )
            else:
                weighted = (y * scatter_weights.unsqueeze(1).to(y.dtype)).to(
                    scatter_out.dtype
                )
                scatter_out.index_add_(0, scatter_tids, weighted)
            if not return_unscattered:
                y = None
        return up_pre, h, y
    if native:
        from mesh.model.triton_ternary_native import (
            build_group_tile_map,
            grouped_ternary_gemm,
            grouped_tile_config,
        )

        if tile_map is None:
            tile_map = build_group_tile_map(
                offsets, counts, active_lids, block_m=grouped_tile_config()[0]
            )
        te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
        weight_format = os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
        activation_format = os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8")
        packed_up = packed_dn = None
        if weight_format == "fp8_fp4":
            packed_up, packed_dn = state.fp4_stacks()
        elif weight_format == "fp8_fp4_2bit":
            packed_up, packed_dn = state.ternary2_stacks()
        up_source = None if state.has_compact_fp4_source else state.t_up
        dn_source = None if state.has_compact_fp4_source else state.t_dn
        fused_relu2 = os.environ.get("MESH_OFFLOAD_FUSED_RELU2", "1") == "1"
        if saved_up_pre is not None:
            up_pre = saved_up_pre
            h = torch.relu(up_pre) ** 2
        elif fused_relu2:
            up_pre, h = grouped_ternary_gemm(
                sorted_x.contiguous(),
                up_source,
                state.a_up,
                te,
                tr0,
                trr,
                ntiles,
                relu2=True,
                zero_fill=not compact,
                source_row_ids=input_row_ids,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_up,
            )
        else:
            up_pre = grouped_ternary_gemm(
                sorted_x.contiguous(),
                up_source,
                state.a_up,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=not compact,
                source_row_ids=input_row_ids,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_up,
            )
            h = torch.relu(up_pre) ** 2
        if scatter is None:
            y = grouped_ternary_gemm(
                h.contiguous(),
                dn_source,
                state.a_dn,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=not compact,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_dn,
            )
        else:
            scatter_out, scatter_tids, scatter_weights = scatter
            scattered_result = grouped_ternary_gemm(
                h.contiguous(),
                dn_source,
                state.a_dn,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=False,
                scatter_out=scatter_out,
                scatter_tids=scatter_tids,
                scatter_weights=scatter_weights,
                return_unscattered=return_unscattered,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_dn,
            )
            y = scattered_result if return_unscattered else None
        return up_pre, h, y
    # Non-native (bf16 reference) path: window-cached dequantized stacks +
    # batched bmm over the padded 3D views — no per-expert host loops, no
    # per-step quantize work (weights are FROZEN within the FAA window; the
    # cache refreshes on boundary uploads).
    assert pad3 is not None
    w_up, w_dn = state.dequant_stacks(sorted_x.dtype)
    x3 = pad3.to3d(sorted_x)
    up3 = (
        pad3.to3d(saved_up_pre)
        if saved_up_pre is not None
        else torch.bmm(x3, w_up[active_lids].transpose(1, 2))
    )
    def carry_bmm(x, projection):
        a, b = carry[projection]
        return torch.bmm(torch.bmm(x, a[active_lids].transpose(1, 2).to(x.dtype)),
                         b[active_lids].transpose(1, 2).to(x.dtype))

    if saved_up_pre is None and "up" in carry:
        up3.add_(carry_bmm(x3, "up"))
    h3 = torch.relu(up3) ** 2
    y3 = torch.bmm(h3, w_dn[active_lids].transpose(1, 2))
    if "down" in carry:
        y3.add_(carry_bmm(h3, "down"))
    up_pre = pad3.from3d(up3, sorted_x.shape[0])
    h = pad3.from3d(h3, sorted_x.shape[0])
    y = pad3.from3d(y3, sorted_x.shape[0])
    return up_pre, h, y


def _grouped_dgrad(
    state: OffloadedExpertState,
    dy: torch.Tensor,
    up_pre: torch.Tensor,
    h: torch.Tensor | None,
    sorted_x: torch.Tensor,
    active_lids: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    *,
    native: bool,
    compact: bool = False,
    pad3: "_Padded3D | None" = None,
    tile_map: _TileMap | None = None,
    input_row_ids: torch.Tensor | None = None,
    scatter_dx: tuple[torch.Tensor, torch.Tensor] | None = None,
    dy_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    h_is_up_pre: bool = False,
    fixed_expert_roster: bool = False,
    max_rows_per_group: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """dh->dx dgrad + per-active-expert wgrads (dx, dW_up, dW_dn) — batched."""
    t0 = time.perf_counter()
    use_cutlass = (
        native and compact and _use_cutlass_grouped_experts(state, active_lids)
    )
    if use_cutlass:
        packed_dn_t = state.cutlass_fp4_projection_stack(
            "down",
            transposed=True,
        )
        dh = _cutlass_grouped_gemm(
            state,
            dy.contiguous(),
            packed_dn_t,
            state.a_dn,
            offsets,
            counts,
            output_features=state.inter,
            max_rows_per_group=max_rows_per_group,
        )
        fuse_relu2_grad_into_quant = (
            os.environ.get("MESH_CUTLASS_FUSED_RELU2_GRAD", "0") == "1"
        )
        fuse_relu2_grad_materialize_quant = (
            not fuse_relu2_grad_into_quant
            and os.environ.get(
                "MESH_CUTLASS_FUSED_RELU2_GRAD_QUANT", "0"
            )
            == "1"
        )
        if fuse_relu2_grad_into_quant:
            g_up = dh
        elif fuse_relu2_grad_materialize_quant:
            g_up = torch.empty_like(dh)
        elif os.environ.get("MESH_FUSED_RELU2_GRAD_MATERIALIZE", "1") == "1":
            from mesh.model.triton_ternary_native import (
                fused_relu2_grad as materialize_relu2_grad,
            )

            g_up = materialize_relu2_grad(dh, up_pre)
        else:
            g_up = dh * (2.0 * torch.relu(up_pre))
        packed_up_t = state.cutlass_fp4_projection_stack(
            "up",
            transposed=True,
        )
        dx_sorted = _cutlass_grouped_gemm(
            state,
            (
                dh
                if fuse_relu2_grad_materialize_quant
                else g_up.to(dy.dtype).contiguous()
            ),
            packed_up_t,
            state.a_up,
            offsets,
            counts,
            output_features=state.d_in,
            max_rows_per_group=max_rows_per_group,
            relu2_grad_gate=(
                up_pre
                if fuse_relu2_grad_into_quant
                or fuse_relu2_grad_materialize_quant
                else None
            ),
            materialized_transform_out=(
                g_up if fuse_relu2_grad_materialize_quant else None
            ),
        )
        if scatter_dx is None:
            dx = dx_sorted
        else:
            dx_out, dx_tids = scatter_dx
            if os.environ.get("MESH_CUTLASS_TILED_SCATTER", "0") == "1":
                from mesh.model.triton_ternary_native import (
                    build_group_tile_map,
                    grouped_scatter,
                    grouped_tile_config,
                )

                if tile_map is None:
                    tile_map = build_group_tile_map(
                        offsets,
                        counts,
                        active_lids,
                        block_m=grouped_tile_config()[0],
                    )
                _te, _tr0, _trr, ntiles, direct_map = _unpack_tile_map(tile_map)
                grouped_scatter(
                    dx_sorted,
                    dx_out,
                    dx_tids,
                    direct_map,
                    ntiles,
                )
            else:
                dx_out.index_add_(0, dx_tids, dx_sorted.to(dx_out.dtype))
            dx = dx_out
    elif native:
        from mesh.model.triton_ternary_native import (
            build_group_tile_map,
            grouped_ternary_gemm,
            grouped_tile_config,
        )

        if tile_map is None:
            tile_map = build_group_tile_map(
                offsets, counts, active_lids, block_m=grouped_tile_config()[0]
            )
        te, tr0, trr, ntiles, direct_map = _unpack_tile_map(tile_map)
        # Boundary-cached contiguous stacks: no full-stack transpose/copy on
        # the microbatch hot path.
        weight_format = os.environ.get("MESH_OFFLOAD_NATIVE_FORMAT", "fp8")
        activation_format = os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8")
        packed_up_t = packed_dn_t = None
        if weight_format == "fp8_fp4":
            packed_up_t, packed_dn_t = state.fp4_stacks(transposed=True)
            if state.has_compact_fp4_source:
                t_up_t = t_dn_t = None
            else:
                # Packed weights carry the actual values. These cheap transpose
                # views provide only logical E/N/K shape metadata to the kernel.
                t_up_t = state.t_up.transpose(1, 2)
                t_dn_t = state.t_dn.transpose(1, 2)
        elif weight_format == "fp8_fp4_2bit":
            packed_up_t, packed_dn_t = state.ternary2_stacks()
            if state.has_compact_fp4_source:
                t_up_t = t_dn_t = None
            else:
                t_up_t = state.t_up.transpose(1, 2)
                t_dn_t = state.t_dn.transpose(1, 2)
        else:
            t_up_t, t_dn_t = state.transposed_ternary_stacks()
        if os.environ.get("MESH_OFFLOAD_FUSED_RELU2", "1") == "1":
            g_up = grouped_ternary_gemm(
                dy.contiguous(),
                t_dn_t,
                state.a_dn,
                te,
                tr0,
                trr,
                ntiles,
                relu2_grad=up_pre,
                zero_fill=not compact,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_dn_t,
                packed_weights_transposed=(
                    weight_format == "fp8_fp4_2bit" or state.fp4_single_cache
                ),
                xq=dy_quantized[0] if dy_quantized is not None else None,
                xs=dy_quantized[1] if dy_quantized is not None else None,
            )
        else:
            dh = grouped_ternary_gemm(
                dy.contiguous(),
                t_dn_t,
                state.a_dn,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=not compact,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_dn_t,
                packed_weights_transposed=(
                    weight_format == "fp8_fp4_2bit" or state.fp4_single_cache
                ),
                xq=dy_quantized[0] if dy_quantized is not None else None,
                xs=dy_quantized[1] if dy_quantized is not None else None,
            )
            g_up = dh * (2.0 * torch.relu(up_pre))
        if scatter_dx is None:
            dx = grouped_ternary_gemm(
                g_up.to(dy.dtype).contiguous(),
                t_up_t,
                state.a_up,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=not compact,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_up_t,
                    packed_weights_transposed=(
                        weight_format == "fp8_fp4_2bit" or state.fp4_single_cache
                    ),
            )
        else:
            dx_out, dx_tids = scatter_dx
            grouped_ternary_gemm(
                g_up.to(dy.dtype).contiguous(),
                t_up_t,
                state.a_up,
                te,
                tr0,
                trr,
                ntiles,
                zero_fill=False,
                scatter_out=dx_out,
                scatter_tids=dx_tids,
                direct_map=direct_map,
                weight_format=weight_format,
                activation_format=activation_format,
                packed_weights=packed_up_t,
                    packed_weights_transposed=(
                        weight_format == "fp8_fp4_2bit" or state.fp4_single_cache
                    ),
            )
            dx = dx_out
    else:
        assert pad3 is not None
        w_up, w_dn = state.dequant_stacks(dy.dtype)
        dy3 = pad3.to3d(dy)
        dh3 = torch.bmm(dy3, w_dn[active_lids])
        dh = pad3.from3d(dh3, dy.shape[0])
        g_up = dh * (2.0 * torch.relu(up_pre))
        g3 = pad3.to3d(g_up.to(dy.dtype))
        dx3 = torch.bmm(g3, w_up[active_lids])
        dx = pad3.from3d(dx3, dy.shape[0])
    # Batched per-active-expert wgrads (bf16 accumulate matches the existing
    # grouped backward's precision).
    t_w = time.perf_counter()
    direct_wgrad_accum = (
        native
        and compact
        and state.gpu_accums
        and os.environ.get("MESH_OFFLOAD_DIRECT_WGRAD_ACCUM", "0") == "1"
    )
    accum_up = accum_dn = None
    if direct_wgrad_accum:
        accum_up, accum_dn = state._step_target()
    dW_up, dW_dn = batched_padded_wgrads(
        dy,
        up_pre if h_is_up_pre else h,
        g_up,
        sorted_x,
        pad3,
        offsets=offsets,
        counts=counts,
        right_row_ids=input_row_ids,
        accum_up=accum_up,
        accum_dn=accum_dn,
        active_lids=active_lids if direct_wgrad_accum else None,
        h_is_up_pre=h_is_up_pre,
        g_up_gate=(
            up_pre
            if use_cutlass
            and os.environ.get("MESH_CUTLASS_FUSED_RELU2_GRAD", "0") == "1"
            else None
        ),
    )
    if direct_wgrad_accum:
        if fixed_expert_roster:
            torch.maximum(
                state.touched_mask,
                (counts > 0).to(dtype=state.touched_mask.dtype),
                out=state.touched_mask,
            )
        else:
            state.touched_mask.index_fill_(0, active_lids, 1)
    now = time.perf_counter()
    state.wgrad_ms += (now - t_w) * 1000.0
    state.dgrad_ms += (t_w - t0) * 1000.0
    return dx, dW_up, dW_dn


class _OffloadedMoEFn(torch.autograd.Function):
    """Assignment-level offloaded expert dispatch.

    Differentiable inputs: expert_input, a_wts (per-assignment routing
    weights).  Expert weights live as non-differentiable int8+alpha stacks;
    their wgrads are computed in backward and handed to state.sink() (the CPU
    window accumulators) instead of autograd.
    """

    @staticmethod
    def forward(ctx, expert_input, a_wts, a_tids, a_leids, state):
        n_tokens, d_model = expert_input.shape
        out = torch.zeros_like(expert_input)
        native = _native_ok(expert_input, state.inter, state.d_in)
        compact = (
            native
            and os.environ.get("MESH_OFFLOAD_TRITON_WGRAD", "0") == "1"
            and os.environ.get("MESH_OFFLOAD_COMPACT_LAYOUT", "1") == "1"
        )
        indirect_mode = os.environ.get("MESH_OFFLOAD_INDIRECT_INPUT", "0").strip().lower()
        indirect_input = compact and indirect_mode not in {"", "0", "false", "off"}
        fixed_expert_roster = (
            os.environ.get("MESH_OFFLOAD_FIXED_EXPERT_ROSTER", "0") == "1"
        )
        recompute_mode = os.environ.get("MESH_OFFLOAD_RECOMPUTE", "full").strip().lower()
        if recompute_mode not in {"full", "up", "none"}:
            raise ValueError(
                "MESH_OFFLOAD_RECOMPUTE must be one of 'full', 'up', or 'none'"
            )
        layout = _build_flat_layout(
            expert_input,
            a_leids,
            a_tids,
            compact=compact,
            materialize_input=not indirect_input,
            fixed_active_lids=state.all_lids if fixed_expert_roster else None,
        )
        ctx.state = state
        ctx._n_tokens = n_tokens
        ctx._d_model = d_model
        ctx._in_dtype = expert_input.dtype
        ctx._wts_dtype = a_wts.dtype
        ctx._n_assign = int(a_wts.numel())
        if layout is None:
            ctx._zero = True
            return out
        ctx._zero = False
        (
            sorted_x,
            active_lids,
            offsets,
            counts,
            s_tids,
            sort_order,
            real_rows,
            total_padded,
            n_real,
            max_count,
        ) = layout
        ctx._native = native
        ctx._compact = compact
        ctx._fixed_expert_roster = fixed_expert_roster
        ctx._indirect_input = indirect_mode in {"1", "all", "backward"}
        ctx._recompute_mode = recompute_mode
        ctx._deterministic_route = (
            native
            and compact
            and os.environ.get("MESH_OFFLOAD_DETERMINISTIC_ROUTE", "0") == "1"
        )
        ctx._route_accumulate_fp32 = (
            ctx._deterministic_route
            and os.environ.get("MESH_OFFLOAD_ROUTE_ACCUM_FP32", "0") == "1"
        )
        # Cache the layout scalars so backward rebuilds with ZERO host syncs.
        ctx._total_padded = total_padded
        ctx._layout_n_real = n_real
        ctx._layout_max_count = max_count
        # Top-k indices are unique per token, so no expert can receive more
        # than one row per token even though the flat layout has top_k rows.
        _check_cutlass_group_capacity(state, active_lids, counts, n_tokens)
        pad3 = None
        if not native:
            assert real_rows is not None
            t_pad = time.perf_counter()
            pad3 = _Padded3D(
                offsets,
                counts,
                real_rows,
                total_padded,
                expert_input.device,
                n_real=n_real,
                max_count=max_count,
            )
            state.pad_ms += (time.perf_counter() - t_pad) * 1000.0
        tile_map = None
        if native:
            from mesh.model.triton_ternary_native import (
                build_group_tile_direct,
                build_group_tile_map,
                grouped_tile_config,
            )

            block_m = grouped_tile_config()[0]

            if (
                compact
                and os.environ.get("MESH_OFFLOAD_DIRECT_TILE_MAP", "1") == "1"
            ):
                tile_map = build_group_tile_direct(
                    offsets,
                    counts,
                    active_lids,
                    total_rows=n_real,
                    block_m=block_m,
                )
            else:
                tile_map = build_group_tile_map(
                    offsets, counts, active_lids, block_m=block_m
                )
        s_wts = a_wts.detach()[sort_order]
        fused_scatter = (
            native
            and compact
            and not ctx._deterministic_route
            and os.environ.get("MESH_OFFLOAD_FUSED_SCATTER", "0") == "1"
        )
        _up_pre, _h, y = _grouped_forward(
            state,
            sorted_x,
            active_lids,
            offsets,
            counts,
            native=native,
            compact=compact,
            pad3=pad3,
            tile_map=tile_map,
            scatter=(out, s_tids, s_wts) if fused_scatter else None,
            input_row_ids=s_tids if indirect_input else None,
            return_unscattered=recompute_mode == "none",
            fuse_relu2_quant=recompute_mode == "none",
            max_rows_per_group=n_tokens,
        )
        if ctx._deterministic_route:
            assert y is not None
            from mesh.model.triton_ternary_native import deterministic_route_reduce

            out = deterministic_route_reduce(
                y,
                a_tids,
                sort_order,
                n_tokens,
                weights=a_wts.detach(),
                max_assignments=int(
                    os.environ.get("MESH_OFFLOAD_MAX_ASSIGNMENTS_PER_TOKEN", "64")
                ),
                accumulate_fp32=ctx._route_accumulate_fp32,
            )
        elif not fused_scatter:
            assert y is not None
            y_real = y if compact else y[real_rows]
            weighted = y_real * s_wts.unsqueeze(1).to(y.dtype)
            out.index_add_(0, s_tids, weighted.to(out.dtype))
        tile_saved: tuple[torch.Tensor, ...] = ()
        if tile_map is not None:
            tile_saved = (
                tile_map[:4]
                if len(tile_map) == 5
                else (tile_map[0], tile_map[1], tile_map[2], tile_map[2])
            )
        forward_saved: tuple[torch.Tensor, ...] = ()
        if recompute_mode == "up":
            forward_saved = (_up_pre,)
        elif recompute_mode == "none":
            if y is None:
                raise RuntimeError("no-recompute expert mode requires unscattered output")
            forward_saved = (_up_pre, y)
        ctx.save_for_backward(
            expert_input,
            a_wts,
            a_tids,
            a_leids,
            active_lids,
            offsets,
            counts,
            sort_order,
            *tile_saved,
            *forward_saved,
        )
        ctx._tile_saved_count = len(tile_saved)
        ctx._tile_direct = tile_map is not None and len(tile_map) == 5
        ctx._tile_count = tile_map[-1] if tile_map is not None else 0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if getattr(ctx.state, "canonical_carry", {}):
            raise RuntimeError("canonical carry resident bank is inference-only")
        if ctx._zero:
            return (
                torch.zeros(
                    ctx._n_tokens, ctx._d_model, dtype=ctx._in_dtype, device=grad_output.device
                ),
                torch.zeros(ctx._n_assign, dtype=ctx._wts_dtype, device=grad_output.device),
                None,
                None,
                None,
            )
        saved = ctx.saved_tensors
        (
            expert_input,
            a_wts,
            a_tids,
            a_leids,
            active_lids,
            offsets,
            counts,
            sort_order,
        ) = saved[:8]
        state = ctx.state
        device = grad_output.device
        # Rebuild the sorted layout (recompute-not-save, like the bmm path).
        # All scalars come from the forward's cached ints — no host syncs.
        s_tids = a_tids[sort_order]
        s_wts = a_wts.detach()[sort_order]
        n_real = ctx._layout_n_real
        compact = ctx._compact
        total_padded = ctx._total_padded
        indirect_input = ctx._indirect_input
        if indirect_input:
            real_rows = None
            sorted_x = expert_input.detach()
        elif compact:
            real_rows = None
            sorted_x = expert_input.detach()[s_tids].contiguous()
        else:
            real_rows = torch.repeat_interleave(offsets, counts) + (
                torch.arange(n_real, device=device)
                - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            )
            sorted_x = torch.zeros(
                total_padded, ctx._d_model, dtype=expert_input.dtype, device=device
            )
            sorted_x[real_rows] = expert_input.detach()[s_tids]
        native = ctx._native
        if native:
            tile_map = (
                (*saved[8:12], ctx._tile_count)
                if ctx._tile_direct
                else (*saved[8:11], ctx._tile_count)
            )
        else:
            tile_map = None
        pad3 = None
        if not compact:
            assert real_rows is not None
            t_pad = time.perf_counter()
            pad3 = _Padded3D(
                offsets,
                counts,
                real_rows,
                total_padded,
                device,
                n_real=n_real,
                max_count=ctx._layout_max_count,
            )
            state.pad_ms += (time.perf_counter() - t_pad) * 1000.0
        forward_saved = saved[8 + ctx._tile_saved_count :]
        if ctx._recompute_mode == "full":
            up_pre, h, y = _grouped_forward(
                state,
                sorted_x,
                active_lids,
                offsets,
                counts,
                native=native,
                compact=compact,
                pad3=pad3,
                tile_map=tile_map,
                input_row_ids=s_tids if indirect_input else None,
                max_rows_per_group=ctx._n_tokens,
            )
        elif ctx._recompute_mode == "up":
            (saved_up_pre,) = forward_saved
            up_pre, h, y = _grouped_forward(
                state,
                sorted_x,
                active_lids,
                offsets,
                counts,
                native=native,
                compact=compact,
                pad3=pad3,
                tile_map=tile_map,
                input_row_ids=s_tids if indirect_input else None,
                saved_up_pre=saved_up_pre,
                max_rows_per_group=ctx._n_tokens,
            )
        else:
            up_pre, y = forward_saved
            h = None
        assert y is not None
        y_real = y if compact else y[real_rows]
        fused_route_bwd = (
            compact
            and native
            and os.environ.get("MESH_OFFLOAD_FUSED_ROUTE_BWD", "0") == "1"
        )
        dy_quantized = None
        if fused_route_bwd:
            fused_route_quant = (
                os.environ.get("MESH_OFFLOAD_FUSED_ROUTE_QUANT", "0") == "1"
                and os.environ.get("MESH_OFFLOAD_ACT_FORMAT", "fp8") == "fp8"
            )
            if fused_route_quant:
                from mesh.model.triton_ternary_native import (
                    fused_route_backward_quantized,
                )

                dy_real, grad_wts, dy_q, dy_scales = fused_route_backward_quantized(
                    grad_output,
                    y_real,
                    s_tids,
                    s_wts,
                    sort_order,
                )
                dy_quantized = (dy_q, dy_scales)
            else:
                from mesh.model.triton_ternary_native import fused_route_backward

                dy_real, grad_wts = fused_route_backward(
                    grad_output,
                    y_real,
                    s_tids,
                    s_wts,
                    sort_order,
                )
        else:
            go_real = grad_output[s_tids]
            # Routing-weight grad: dot(grad_out, unweighted expert output).
            gw_sorted = (go_real.float() * y_real.float()).sum(dim=-1)
            grad_wts = torch.zeros(ctx._n_assign, dtype=torch.float32, device=device)
            grad_wts.index_copy_(0, sort_order, gw_sorted)
            # dy (router-weighted) in the same sorted layout as the expert output.
            dy_real = (go_real * s_wts.unsqueeze(1).to(go_real.dtype)).to(
                expert_input.dtype
            )
        if compact:
            dy = dy_real.contiguous()
        else:
            dy = torch.zeros(
                total_padded, ctx._d_model, dtype=expert_input.dtype, device=device
            )
            dy[real_rows] = dy_real
        grad_x = torch.zeros(
            ctx._n_tokens, ctx._d_model, dtype=ctx._in_dtype, device=device
        )
        fused_dx_scatter = (
            compact
            and native
            and not ctx._deterministic_route
            and os.environ.get("MESH_OFFLOAD_FUSED_DGRAD_SCATTER", "0") == "1"
        )
        dx_sorted, dW_up, dW_dn = _grouped_dgrad(
            state,
            dy,
            up_pre,
            h,
            sorted_x,
            active_lids,
            offsets,
            counts,
            native=native,
            compact=compact,
            pad3=pad3,
            tile_map=tile_map,
            input_row_ids=s_tids if indirect_input else None,
            scatter_dx=(grad_x, s_tids) if fused_dx_scatter else None,
            dy_quantized=dy_quantized,
            h_is_up_pre=ctx._recompute_mode == "none",
            fixed_expert_roster=ctx._fixed_expert_roster,
            max_rows_per_group=ctx._n_tokens,
        )
        if ctx._deterministic_route:
            from mesh.model.triton_ternary_native import deterministic_route_reduce

            dx_real = dx_sorted if compact else dx_sorted[real_rows]
            grad_x = deterministic_route_reduce(
                dx_real,
                a_tids,
                sort_order,
                ctx._n_tokens,
                max_assignments=int(
                    os.environ.get("MESH_OFFLOAD_MAX_ASSIGNMENTS_PER_TOKEN", "64")
                ),
                accumulate_fp32=ctx._route_accumulate_fp32,
            ).to(ctx._in_dtype)
        elif not fused_dx_scatter:
            dx_real = dx_sorted if compact else dx_sorted[real_rows]
            grad_x.index_add_(0, s_tids, dx_real.to(ctx._in_dtype))
        # Hand the GPU tensor of local ids to the sink — its .tolist() happens
        # at drain time (which already host-blocks on the copy event), not
        # inline in backward.
        if dW_up is not None and dW_dn is not None:
            state.sink(active_lids, dW_up, dW_dn)
        return grad_x, grad_wts.to(ctx._wts_dtype), None, None, None


@torch.compiler.disable
def offloaded_assignments_forward(
    state: OffloadedExpertState,
    expert_input: torch.Tensor,
    a_eids: torch.Tensor,
    a_tids: torch.Tensor,
    a_wts: torch.Tensor,
    *,
    assume_all_local: bool = False,
) -> torch.Tensor:
    """Offloaded dispatch over flat (expert, token, weight) assignments.

    This function is intentionally a Dynamo graph boundary. Its custom
    autograd path mutates persistent FAA gradient buffers and consumes expert
    stacks that are updated in-place between compiled model calls. Treating
    those tensors as graph constants is both semantically wrong and has caused
    deterministic non-finite training after the first boundary updates.

    Assignments whose GLOBAL expert id is not in the local stacks are dropped
    (their routing-weight grads are zero here; the caller's surrogate path
    owns them).  Callers that pre-filter to the local set (the surrogate
    owned-path split and the plain all-expert mode) pass assume_all_local=True
    to skip the keep-mask check — `bool(keep.all())` is a per-dispatch host
    sync on CUDA.
    """
    federated_relora = getattr(state, "federated_relora", None)
    if federated_relora is not None:
        from mesh.model.federated_relora import (
            federated_relora_assignments_forward,
        )

        return federated_relora_assignments_forward(
            federated_relora,
            expert_input,
            a_eids,
            a_tids,
            a_wts,
        )

    leids = state.g2l[a_eids]
    if not assume_all_local:
        keep = leids >= 0
        if not bool(keep.all()):
            a_wts_kept = a_wts[keep]
            out = _OffloadedMoEFn.apply(
                expert_input, a_wts_kept, a_tids[keep].detach(), leids[keep].detach(), state
            )
            return out
    return _OffloadedMoEFn.apply(
        expert_input, a_wts, a_tids.detach(), leids.detach(), state
    )


def offloaded_routed_forward(
    layer,
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Plain-mode (no surrogates) routed dispatch under offload."""
    state = layer._offload_state
    n_tokens, top_k = indices.shape
    runtime = getattr(state, "federated_relora", None)
    token_chunk = _longctx.expert_token_chunk() if runtime is not None else 0
    if token_chunk > 0 and n_tokens > token_chunk:
        from mesh.model.federated_relora import federated_relora_routed_forward_tiled

        # Long-context expert token tiling (mesh.model.longctx). The tiled
        # path is its own Dynamo boundary; the flag-off path below is the
        # historical dispatch, untouched. No attention or router computation
        # is split here.
        return federated_relora_routed_forward_tiled(
            runtime, expert_input, indices, weights, token_chunk
        )
    flat_eids = indices.reshape(-1)
    flat_wts = weights.reshape(-1)
    flat_tids = (
        torch.arange(n_tokens, device=expert_input.device)
        .unsqueeze(1)
        .expand(-1, top_k)
        .reshape(-1)
    )
    return offloaded_assignments_forward(
        state, expert_input, flat_eids, flat_tids, flat_wts, assume_all_local=True
    )


# -- boundary replay ------------------------------------------------------------


def cpu_adamw_replay(
    state: OffloadedExpertState,
    local_id: int,
    mean_grad_up: torch.Tensor,
    mean_grad_dn: torch.Tensor,
    *,
    lrs: list[float],
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> None:
    """Canonical FAA replay on the CPU masters: len(lrs) logical AdamW steps
    with the window-mean grad — identical math to _adamw_microstep_param."""
    t0 = time.perf_counter()
    st = state.opt_state.get(local_id)
    if st is None:
        st = {
            "m_up": torch.zeros_like(state.masters_up[local_id]),
            "v_up": torch.zeros_like(state.masters_up[local_id]),
            "m_dn": torch.zeros_like(state.masters_dn[local_id]),
            "v_dn": torch.zeros_like(state.masters_dn[local_id]),
            "step": 0.0,
        }
        state.opt_state[local_id] = st
    b1, b2 = float(betas[0]), float(betas[1])
    for master, g, mk, vk in (
        (state.masters_up[local_id], mean_grad_up, "m_up", "v_up"),
        (state.masters_dn[local_id], mean_grad_dn, "m_dn", "v_dn"),
    ):
        m, v = st[mk], st[vk]
        step = float(st["step"])
        g32 = g.float()
        replay_kwargs = {
            "lrs": lrs,
            "step": step,
            "betas": (b1, b2),
            "eps": eps,
            "weight_decay": weight_decay,
        }
        if cpp_adamw_replay_(master, m, v, g32, **replay_kwargs) or fused_adamw_replay_(
            master,
            m,
            v,
            g32,
            **replay_kwargs,
        ):
            state.cpu_replay_fused_calls += 1
            continue
        state.cpu_replay_eager_calls += 1
        for j, lr in enumerate(lrs):
            step_j = step + j + 1
            if weight_decay:
                master.mul_(1.0 - float(lr) * float(weight_decay))
            m.mul_(b1).add_(g32, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
            bc1 = 1.0 - b1**step_j
            bc2 = 1.0 - b2**step_j
            denom = v.sqrt().div_(math.sqrt(bc2)).add_(eps)
            master.addcdiv_(m, denom, value=-(float(lr) / bc1))
    st["step"] = float(st["step"]) + len(lrs)
    state.cpu_replay_ms += (time.perf_counter() - t0) * 1000.0


def _fence_owner_masters(states_with_layer_idx) -> None:
    """Land in-flight owner master updates before reading the fp32 masters.

    The federated ReLoRA optimizer installs ``state.owner_master_fence``
    when MESH_FEDERATED_RELORA_ASYNC_OWNER_FOLD=1 (its landing worker writes
    the masters asynchronously); absent -> nothing to wait for.
    """
    seen: set[int] = set()
    for _layer_idx, state in states_with_layer_idx:
        fence = getattr(state, "owner_master_fence", None)
        if fence is None:
            continue
        # Each state holds its own bound-method object; dedup on the
        # bound instance (the optimizer) so one drain covers every layer.
        owner = getattr(fence, "__self__", fence)
        if id(owner) in seen:
            continue
        seen.add(id(owner))
        fence()


def export_expert_weights_into_state_dict(
    states_with_layer_idx: list[tuple[int, OffloadedExpertState]],
    state_dict: dict,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Inject the CPU masters back into a model state_dict under the original
    parameter names, so offload checkpoints stay loadable by a NON-offload
    model (and by an offload run, whose install derives masters from the
    loaded weights before de-registration).  Returns tensors injected."""
    # Owner-master lane (federated_relora_owner_lane.py): an owner step may
    # still be landing into these masters on the lane worker; fence first.
    _fence_owner_masters(states_with_layer_idx)
    # PARALLEL CONVERSION (2026-08-25 checkpoint-build profile): the
    # fp32->bf16 master conversion is pure CPU work that releases the
    # GIL; single-threaded it dominated the save-wave build phase after
    # the fast shard writer removed the serialization cost. Thread-pooled
    # per expert; results land in the dict from the main thread order-
    # independently (unique keys).
    jobs = []
    for layer_idx, state in states_with_layer_idx:
        for lid, eid in enumerate(state.expert_ids):
            if lid not in state.masters_up:
                # Host-sharded: this rank does not own the master.  The
                # caller (DDP export) fills these via an owner broadcast.
                continue
            jobs.append((layer_idx, state, lid, eid))
    if not jobs:
        return 0
    import concurrent.futures as _cf
    import os as _os

    workers = max(
        1, int(_os.environ.get("MESH_SAVE_EXPORT_THREADS", "8") or 8)
    )

    def _convert(job):
        layer_idx, state, lid, eid = job
        return (
            layer_idx,
            eid,
            state.masters_up[lid].detach().to(dtype).clone(),
            state.masters_dn[lid].detach().to(dtype).clone(),
        )

    if workers <= 1 or len(jobs) < 4:
        converted = [_convert(job) for job in jobs]
    else:
        with _mesh_threads.ThreadPoolExecutor(max_workers=workers) as pool:
            converted = list(pool.map(_convert, jobs))
    n = 0
    for layer_idx, eid, up, dn in converted:
        state_dict[f"layers.{layer_idx}.experts.{eid}.up_proj.weight"] = up
        state_dict[f"layers.{layer_idx}.experts.{eid}.down_proj.weight"] = dn
        n += 2
    return n


@torch.no_grad()
def export_quantized_expert_weights_into_state_dict(
    states_with_layer_idx: list[tuple[int, OffloadedExpertState]],
    state_dict: dict,
    *,
    dtype: torch.dtype = torch.bfloat16,
    chunk_experts: int = 8,
) -> int:
    """Inject every resident expert's exact deployed ternary function.

    Host-sharded training checkpoints retain owner FP32 masters separately.
    A final inference checkpoint instead needs one complete, self-contained
    model. Every federated ReLoRA rank has the same packed code bank after the
    final fold, so rank 0 can reconstruct that model without gathering masters.
    """
    _fence_owner_masters(states_with_layer_idx)
    n = 0
    chunk_experts = max(1, int(chunk_experts))
    for layer_idx, state in states_with_layer_idx:
        for start in range(0, len(state.expert_ids), chunk_experts):
            stop = min(len(state.expert_ids), start + chunk_experts)
            lids = torch.arange(start, stop, dtype=torch.long, device=state.device)
            t_up, t_dn = state.ternary_rows(lids)
            up = (
                t_up.float()
                * state.a_up.index_select(0, lids).float().reshape(lids.numel(), -1, 1)
            ).to(device="cpu", dtype=dtype)
            dn = (
                t_dn.float()
                * state.a_dn.index_select(0, lids).float().reshape(lids.numel(), -1, 1)
            ).to(device="cpu", dtype=dtype)
            for row, lid in enumerate(range(start, stop)):
                eid = state.expert_ids[lid]
                state_dict[f"layers.{layer_idx}.experts.{eid}.up_proj.weight"] = (
                    up[row].clone()
                )
                state_dict[
                    f"layers.{layer_idx}.experts.{eid}.down_proj.weight"
                ] = dn[row].clone()
                n += 2
    return n


def offload_optimizer_state_dict(
    states: list[OffloadedExpertState],
) -> dict:
    """CPU Adam replay state for checkpointing (keyed by layer_key/expert id)."""
    payload: dict = {}
    for state in states:
        entry: dict = {}
        for lid, st in state.opt_state.items():
            entry[int(state.expert_ids[lid])] = {
                k: (v.detach().clone() if torch.is_tensor(v) else float(v))
                for k, v in st.items()
            }
        payload[state.layer_key] = entry
    return payload


def load_offload_optimizer_state_dict(
    states: list[OffloadedExpertState],
    payload: dict,
) -> int:
    """Restore CPU Adam replay state saved by offload_optimizer_state_dict."""
    loaded = 0
    serialized = sum(len(entry) for entry in payload.values())
    by_key = {state.layer_key: state for state in states}
    for layer_key, entry in payload.items():
        state = by_key.get(layer_key)
        if state is None:
            continue
        for eid, st in entry.items():
            lid = state.lid_of.get(int(eid))
            if lid is None:
                continue
            state.opt_state[lid] = {
                k: (v.clone() if torch.is_tensor(v) else float(v)) for k, v in st.items()
            }
            loaded += 1
    if loaded != serialized:
        # A partial restore is a roster mismatch (layer keys or expert ids
        # moved between save and load): the missing experts silently restart
        # their moments from zero. Loud, not fatal -- the caller may be
        # deliberately reshaping the fleet.
        print(
            "[expert-offload] WARNING: optimizer state restore matched "
            f"{loaded} of {serialized} serialized experts; the remainder "
            "restart their Adam moments from zero",
            flush=True,
        )
    return loaded


def requantize_master(
    state: OffloadedExpertState, local_id: int
) -> tuple[torch.Tensor, float, torch.Tensor, float]:
    """Requantize the OWNED CPU master to (t_up, a_up, t_dn, a_dn) on CPU.

    Owner-only under host sharding — the returned int8+alpha payload is what
    the owner broadcasts to the other ranks at a boundary."""
    from mesh.model.row_scales import QuantizerFormat
    fmt = QuantizerFormat.sealed()
    tu, au = _ternary_quantize_master(state.masters_up[local_id], fmt)
    td, ad = _ternary_quantize_master(state.masters_dn[local_id], fmt)
    return tu, au, td, ad


def apply_expert_update(
    state: OffloadedExpertState,
    local_id: int,
    t_up_cpu: torch.Tensor,
    a_up: float,
    t_dn_cpu: torch.Tensor,
    a_dn: float,
) -> int:
    """Upload an int8+alpha expert update into the GPU stacks in place.

    Runs on EVERY rank (owner and broadcast receivers).  Uses pinned int8
    staging + non_blocking H2D on the current stream, so any subsequent
    forward on that stream (surrogate refit, next step) is ordered after the
    upload.  Returns bytes uploaded.
    """
    t0 = time.perf_counter()
    if state.device.type == "cuda":
        if state._h2d_inflight and state._h2d_event is not None:
            # The pinned staging is shared across boundary uploads — wait for
            # the previous H2D before overwriting it on the CPU side.
            state._h2d_event.synchronize()
        state.upload_up.copy_(t_up_cpu)
        state.upload_dn.copy_(t_dn_cpu)
        idx = torch.tensor([local_id], dtype=torch.long, device=state.device)
        state.update_ternary_rows(idx, state.upload_up.unsqueeze(0), state.upload_dn.unsqueeze(0))
        if state._h2d_event is not None:
            state._h2d_event.record()
            state._h2d_inflight = True
    else:
        idx = torch.tensor([local_id], dtype=torch.long, device=state.device)
        state.update_ternary_rows(idx, t_up_cpu.unsqueeze(0), t_dn_cpu.unsqueeze(0))
    state.a_up[local_id] = torch.as_tensor(a_up, device=state.device, dtype=state.a_up.dtype).reshape_as(state.a_up[local_id])
    state.a_dn[local_id] = torch.as_tensor(a_dn, device=state.device, dtype=state.a_dn.dtype).reshape_as(state.a_dn[local_id])
    state.refresh_dequant_rows([local_id])
    nb = t_up_cpu.numel() + t_dn_cpu.numel() + 8
    state.upload_bytes += nb
    state.h2d_ms += (time.perf_counter() - t0) * 1000.0
    return nb


def requantize_and_upload(state: OffloadedExpertState, local_id: int) -> int:
    """Owner-side compose: requantize the CPU master and upload in place."""
    tu, au, td, ad = requantize_master(state, local_id)
    return apply_expert_update(state, local_id, tu, au, td, ad)


def requantize_masters_batched(
    state: OffloadedExpertState, local_ids: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched absmean requantization of OWNED masters.

    Returns (t_up [n,inter,d] int8, a_up [n] fp32, t_dn, a_dn) on CPU —
    identical per-matrix math to _ternary_quantize_master, one vectorized
    round/clamp per matrix stack instead of a per-expert loop. Two-scalar
    format only (the non-federated boundary path): refuse the row format
    rather than silently publish global absmean scales."""
    from mesh.model.row_scales import QuantizerFormat
    fmt = QuantizerFormat.sealed()
    if fmt.ternary_24 and fmt.ternary_24_pattern != "pair8":
        raise ValueError("requantize_masters_batched requires MESH_TERNARY_24_PATTERN=pair8; use the federated fold")
    if fmt.row_scales:
        raise RuntimeError("requantize_masters_batched is a two-scalar path; MESH_TERNARY_ROW_SCALES=1 uses the federated fold")
    mu = torch.stack([state.masters_up[local_id].float() for local_id in local_ids])
    md = torch.stack([state.masters_dn[local_id].float() for local_id in local_ids])
    au = mu.abs().mean(dim=(1, 2)).clamp(min=1e-5)
    ad = md.abs().mean(dim=(1, 2)).clamp(min=1e-5)
    tu = torch.round(mu / au.view(-1, 1, 1)).clamp_(-1, 1).to(torch.int8)
    td = torch.round(md / ad.view(-1, 1, 1)).clamp_(-1, 1).to(torch.int8)
    return tu, au, td, ad


def apply_expert_updates_batched(
    state: OffloadedExpertState,
    local_ids: list[int],
    t_up_rows: torch.Tensor,  # (n, inter, d) int8 cpu
    a_up_rows: torch.Tensor,  # (n,) fp32 cpu
    t_dn_rows: torch.Tensor,  # (n, d, inter) int8 cpu
    a_dn_rows: torch.Tensor,  # (n,) fp32 cpu
) -> int:
    """One H2D + one index_copy_ per matrix for a whole boundary batch
    (replaces per-expert staged uploads), then refresh the dequant cache rows.
    Runs identically on owner and broadcast receivers."""
    if not local_ids:
        return 0
    t0 = time.perf_counter()
    device = state.device
    # One existing fence covers both live-stack writes and pinned host reuse.
    if device.type == "cuda" and state._h2d_inflight and state._h2d_event is not None:
        state._h2d_event.synchronize()
    staging = None
    if state.pinned_host_staging and device.type == "cuda":
        from mesh.runtime.host_staging import HostStaging
        if state._batch_host_staging is None:
            state._batch_host_staging = HostStaging(len(state.expert_ids), device=device)
        staging = state._batch_host_staging
        ids_host = staging.copy("ids", torch.tensor(local_ids, dtype=torch.long))
        t_up_rows = staging.copy("up", t_up_rows)
        t_dn_rows = staging.copy("dn", t_dn_rows)
        a_up_rows = staging.copy("alpha_up", a_up_rows.float())
        a_dn_rows = staging.copy("alpha_dn", a_dn_rows.float())
        idx = ids_host.to(device, non_blocking=True)
    else:
        idx = torch.tensor(local_ids, dtype=torch.long, device=device)
    state.update_ternary_rows(idx, t_up_rows, t_dn_rows)
    state.a_up.index_copy_(0, idx, a_up_rows.float().to(device, non_blocking=staging is not None))
    state.a_dn.index_copy_(0, idx, a_dn_rows.float().to(device, non_blocking=staging is not None))
    if device.type == "cuda" and state._h2d_event is not None:
        state._h2d_event.record()
        state._h2d_inflight = True
    state.refresh_dequant_rows(local_ids)
    nb = int(t_up_rows.numel() + t_dn_rows.numel() + 8 * len(local_ids))
    state.upload_bytes += nb
    state.h2d_ms += (time.perf_counter() - t0) * 1000.0
    return nb


class OffloadBoundaryWorker:
    """One-step-ahead async boundary pipeline (Round A).

    The step thread snapshots the due batch (post-spike commit, deterministic
    bookkeeping done inline) and submits a closure; this worker runs the
    off-critical-path boundary work (owner reduce -> CPU Adam replay ->
    requantize) on its own CUDA stream when available, and returns the
    CPU-side requantized rows in its result dict.  It NEVER mutates the live
    int8/alpha stacks: the in-place upload (index_copy_ + dequant-cache
    refresh) is applied by the caller at fence() time, on the STEP thread /
    compute stream, strictly ordered before the next forward.  This keeps
    un-fenced (slack>1) batches free of live-stack writes, so a pending batch
    can never race a forward on the compute stream.  FAA stagger makes the
    deferral safe: a due expert's updated weights are only consumed at the
    NEXT optimizer step's forward, after fence() has applied them.

    At most `capacity` batches in flight (submit raises otherwise; batches are
    processed and fenced strictly FIFO), so any collectives inside closures
    keep a total order on their dedicated process group.  capacity>1 is the
    FAA late-boundary slack (MESH_OFFLOAD_BOUNDARY_SLACK): epochs extend and
    consumers see updates one window-tick later — the design's sanctioned
    degradation.  Worker exceptions surface at the next fence().
    """

    def __init__(self, capacity: int = 1) -> None:
        import queue
        import threading

        self.capacity = max(1, int(capacity))
        self._q: "queue.Queue" = queue.Queue(maxsize=self.capacity)
        self._r: "queue.Queue" = queue.Queue(maxsize=self.capacity)
        self._inflight = 0
        self._stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._thread = _mesh_threads.Thread(
            target=self._loop, daemon=True, name="mesh-offload-boundary"
        )
        self._thread.start()

    def _loop(self) -> None:
        import contextlib

        while True:
            item = self._q.get()
            if item is None:
                return
            fn, ready_ev = item
            t0 = time.perf_counter()
            try:
                cm = (
                    torch.cuda.stream(self._stream)
                    if self._stream is not None
                    else contextlib.nullcontext()
                )
                with cm:
                    if ready_ev is not None and self._stream is not None:
                        # Order the worker stream after the submitter's
                        # producer work (snapshot clones, inline NCCL reduce)
                        # — without this the batch could read incomplete
                        # snapshots (streams are unordered by default).
                        self._stream.wait_event(ready_ev)
                    res = fn() or {}
                ev = None
                if self._stream is not None:
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                self._r.put(("ok", res, ev, (time.perf_counter() - t0) * 1000.0))
            except BaseException as exc:  # noqa: BLE001 — surfaced at fence()
                self._r.put(("err", exc, None, (time.perf_counter() - t0) * 1000.0))

    def submit(self, fn) -> None:
        if self._inflight >= self.capacity:
            raise RuntimeError("offload boundary pipeline full — fence() first")
        ready_ev = None
        if self._stream is not None:
            # Producer fence: everything the step thread enqueued before
            # submit (snapshot clones, inline consensus reduces) must land
            # before the worker's stream consumes the batch.
            ready_ev = torch.cuda.Event()
            ready_ev.record()
        self._q.put((fn, ready_ev))
        self._inflight += 1

    @property
    def inflight(self) -> bool:
        return self._inflight > 0

    @property
    def inflight_count(self) -> int:
        return self._inflight

    def fence(self) -> dict:
        """Join the OLDEST in-flight batch; order the compute stream after
        its uploads; return its result dict + timing telemetry."""
        if not self._inflight:
            return {}
        t0 = time.perf_counter()
        status, res, ev, ms = self._r.get()
        self._inflight -= 1
        wait_ms = (time.perf_counter() - t0) * 1000.0
        if status == "err":
            raise res
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        out = dict(res)
        out["offload_boundary_ms"] = ms
        out["offload_fence_wait_ms"] = wait_ms
        return out

    def shutdown(self) -> None:
        self._q.put(None)


_REPLAY_POOL = None


def _replay_worker_budget() -> int:
    """Return the outer replay-task budget without oversubscribing the host.

    The native replay implementation is itself OpenMP-parallel. Budgeting only
    the ThreadPoolExecutor workers multiplies the real runnable thread count by
    ``MESH_OFFLOAD_CPP_REPLAY_THREADS``; on an 8-rank node the old defaults
    could request more than 1,000 CPU threads from 240 physical cores and
    starve CUDA/NCCL progress while a boundary was replaying.
    """
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 8
    local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1))
    per_rank = (
        available
        if os.environ.get("MESH_LOCAL_CPU_AFFINITY", "0") == "1"
        else max(1, available // local_world)
    )
    configured = os.environ.get("MESH_OFFLOAD_REPLAY_WORKERS")
    if configured is None:
        # Leave host capacity for the training thread, NCCL/Gloo progress,
        # dataloading, and CUDA driver callbacks. The C++ replay parallelizes
        # each outer task with OpenMP, so cap the task count by the nested
        # thread product rather than treating every task as single-threaded.
        reserve = min(4, max(2, per_rank // 6))
        cpp_threads = (
            max(1, int(os.environ.get("MESH_OFFLOAD_CPP_REPLAY_THREADS", "1") or 1))
            if os.environ.get("MESH_OFFLOAD_CPP_REPLAY", "0") == "1"
            else 1
        )
        return max(1, min(16, (per_rank - reserve) // cpp_threads))
    return max(1, min(int(configured), per_rank))


def replay_pool():
    """Shared thread pool for boundary CPU Adam replays (experts are
    independent and torch CPU kernels release the GIL).

    The pool is per process. Budget against LOCAL_WORLD_SIZE: using half of
    the entire host from every rank oversubscribes an 8-rank node by ~4x and
    can slow the concurrently executing GPU step through host-memory and CPU
    contention.
    """
    global _REPLAY_POOL
    if _REPLAY_POOL is None:
        import concurrent.futures

        workers = _replay_worker_budget()
        _REPLAY_POOL = _mesh_threads.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="mesh-offload-replay",
        )
        if int(os.environ.get("LOCAL_RANK", "0") or 0) == 0:
            print(
                f"expert-offload replay pool: workers_per_rank={workers} "
                f"local_world={os.environ.get('LOCAL_WORLD_SIZE', '1')}",
                flush=True,
            )
    return _REPLAY_POOL


def estimate_host_bytes(states: list[OffloadedExpertState]) -> dict[str, int]:
    """Estimated per-rank host residency of the offload state (bytes).

    Masters/Adam count only OWNED experts; Adam is the lazy worst case
    (m+v fp32 per owned matrix)."""
    est = {
        "masters": 0,
        "adam_worst": 0,
        "window_accum": 0,
        "step_accum": 0,
        "staging": 0,
        "gpu_accum": 0,
    }
    seen_pools: set[int] = set()
    for st in states:
        for lid in st.owned_lids:
            if lid in st.masters_up:
                est["masters"] += (
                    st.masters_up[lid].numel() + st.masters_dn[lid].numel()
                ) * 4
        est["adam_worst"] = est["masters"] * 2
        _accum_bytes = (
            st.accum_up.numel() + st.accum_dn.numel()
        ) * st.accum_up.element_size()
        _step_bytes = (
            (st.step_up.numel() + st.step_dn.numel()) * st.step_up.element_size()
            if st.step_up is not None
            else 0
        )
        if st.gpu_accums:
            # Round C: accumulators live on the GPU — device residency, not
            # host.  Reported separately so the estimate print stays honest.
            est["gpu_accum"] += _accum_bytes + _step_bytes
        else:
            est["window_accum"] += _accum_bytes
            est["step_accum"] += _step_bytes
        if st.shared_stage is not None:
            if id(st.shared_stage) not in seen_pools and st.shared_stage.stage_up is not None:
                seen_pools.add(id(st.shared_stage))
                est["staging"] += sum(
                    buf["host_ids"].numel() * buf["host_ids"].element_size()
                    for buf in st.shared_stage.bufs if buf.get("host_ids") is not None
                )
                est["staging"] += (
                    st.shared_stage.stage_up.numel() + st.shared_stage.stage_dn.numel()
                ) * 2
        elif st.stage_up is not None:
            est["staging"] += (st.stage_up.numel() + st.stage_dn.numel()) * 2
        est["staging"] += st.upload_up.numel() + st.upload_dn.numel()
        for pool in (st._batch_host_staging, st._prepare_host_staging, st._packed_host_staging):
            if pool is not None:
                est["staging"] += sum(t.numel() * t.element_size() for t in pool.buffers.values())
        if st.stage_ids is not None:
            est["staging"] += st.stage_ids.numel() * st.stage_ids.element_size()
        if st._packed_id_readback is not None and st._packed_id_readback.host is not None:
            tensor = st._packed_id_readback.host
            est["staging"] += tensor.numel() * tensor.element_size()
    est["total"] = sum(v for k, v in est.items() if k not in ("total", "gpu_accum"))
    return est
