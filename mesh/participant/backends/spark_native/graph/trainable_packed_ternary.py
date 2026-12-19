"""Trainable 2-bit packed ternary experts with CPU master weights.

Memory-efficient trainable expert format:
  - GPU: 2-bit packed weights (~458KB/expert) + per-layer staging accumulators
  - CPU: bf16 master weights (~3.7MB/expert, owner only) in pinned memory
  - Forward: dequantize on GPU (no per-expert autograd)
  - Gradient flow: _BatchOwnedSTE in moe.py wraps the stacked weight cache
    with a single autograd node per MoE layer. Backward does add_() into
    per-layer GPU staging buffers on a dedicated CUDA stream.
  - Pipeline: sync staging → reduce(dst=0) → D2H → CPU AdamW → repack → H2D

Staging IS the gradient accumulator — no separate per-expert _grad_buf needed.
Across micro-batches, backward add_() accumulates directly into staging.
This saves ~90GB VRAM vs the two-buffer approach.

This is a side-channel optimizer — expert params are NOT in the main optimizer.
The main optimizer only handles backbone + router + latent projections.

IMPORTANT: With DDP across multiple GPUs, each rank sees different input data
and thus different expert gradients. The pipeline reduces staging buffers
across ranks (dst=0) before the CPU optimizer step.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from mesh.participant.backends.spark_native.graph.packed_ternary import pack_ternary, unpack_ternary

logger = logging.getLogger(__name__)


class TrainablePackedTernaryLinear(nn.Module):
    """Trainable ternary linear layer in 2-bit packed format.

    GPU memory: packed_w (uint8) + alpha (fp32)
    CPU memory: master_weight (bf16, pinned, owner only)

    Forward (individual): dequantize → F.linear (no per-expert autograd)
    Forward (batched BMM): dequantize used by MoE layer, wrapped by _BatchOwnedSTE
    Gradients accumulate in per-layer staging on the MoE layer (no per-expert buffer).
    """

    def __init__(
        self,
        packed_w: torch.Tensor,
        alpha: torch.Tensor,
        out_features: int,
        in_features: int,
        master_weight: torch.Tensor,
        is_owner: bool = True,
    ):
        super().__init__()
        # GPU buffers (registered so state_dict handles them)
        self.register_buffer("packed_w", packed_w)
        self.register_buffer("alpha", alpha)
        self.out_features = out_features
        self.in_features = in_features
        self._is_owner = is_owner

        import os

        _pin = os.environ.get("MESH_PIN_EXPERT_MEMORY", "1") == "1"

        if is_owner:
            # CPU master weight in pinned memory (NOT a parameter — excluded from
            # optimizer and FSDP). Plain attribute so .to(device) doesn't move it.
            self._master_weight = master_weight  # bf16, pinned, (out, in)
        else:
            # Replicas don't need master weights — they get packed_w via broadcast.
            self._master_weight = None

        # _grad_buf removed: staging tensors on MoE layers are now the
        # gradient accumulators (add_() in backward instead of copy_()).

    @staticmethod
    def from_ternary_linear(
        tl,
        device: torch.device,
        is_owner: bool = True,
    ) -> TrainablePackedTernaryLinear:
        """Convert a TernaryLinear to trainable packed format."""
        w = tl.weight.data
        out_features, in_features = w.shape

        alpha = w.abs().mean().clamp(min=1e-5)
        w_quant = (w / alpha).round().clamp(-1, 1).to(torch.int8)
        packed = pack_ternary(w_quant)

        import os

        _pin = os.environ.get("MESH_PIN_EXPERT_MEMORY", "1") == "1"
        master = w.to(torch.bfloat16).cpu()
        if _pin:
            master = master.pin_memory()

        return TrainablePackedTernaryLinear(
            packed_w=packed.to(device),
            alpha=alpha.to(device).float(),
            out_features=out_features,
            in_features=in_features,
            master_weight=master,
            is_owner=is_owner,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Individual expert forward (no autograd through weights).

        Used only for non-batched paths (calibration, diagnostics).
        The training path uses the batched BMM with _BatchOwnedSTE in moe.py.
        """
        w_deq = self.dequantize()
        return F.linear(x, w_deq)

    def repack_from_master(self, h2d_stream: torch.cuda.Stream):
        """Requantize master → pack → H2D via h2d_stream."""
        if self._master_weight is None:
            return
        w = self._master_weight
        alpha = w.float().abs().mean().clamp(min=1e-5)
        w_quant = (w / alpha).round().clamp(-1, 1).to(torch.int8)
        packed = pack_ternary(w_quant)

        with torch.cuda.stream(h2d_stream):
            self.packed_w.copy_(packed.to(self.packed_w.device), non_blocking=True)
            self.alpha.copy_(alpha.float().to(self.alpha.device), non_blocking=True)

    def dequantize(self) -> torch.Tensor:
        """Unpack to bf16 (no autograd). For calibration / diagnostics / cache building."""
        w_int8 = unpack_ternary(self.packed_w, self.out_features, self.in_features)
        return w_int8.to(torch.bfloat16) * self.alpha.to(device=w_int8.device, dtype=torch.bfloat16)

    def extra_repr(self) -> str:
        return (
            f"out={self.out_features}, in={self.in_features}, "
            f"packed_bytes={self.packed_w.numel()}, trainable=True"
        )


class TrainablePackedTernaryExpertMLP(nn.Module):
    """Trainable ternary expert MLP in 2-bit packed format.

    Drop-in replacement for TernaryExpertMLP with major VRAM savings.
    Forward dequantizes on-the-fly. Gradient flow is handled at the MoE layer
    level by _BatchOwnedSTE (one autograd node per layer, bulk non-blocking D2H).
    """

    def __init__(
        self,
        up_proj: TrainablePackedTernaryLinear,
        down_proj: TrainablePackedTernaryLinear,
    ):
        super().__init__()
        self.up_proj = up_proj
        self.down_proj = down_proj

    @staticmethod
    def from_ternary_expert(
        expert,
        device: torch.device,
        is_owner: bool = True,
    ) -> TrainablePackedTernaryExpertMLP:
        """Convert a TernaryExpertMLP to trainable packed format."""
        return TrainablePackedTernaryExpertMLP(
            up_proj=TrainablePackedTernaryLinear.from_ternary_linear(
                expert.up_proj,
                device,
                is_owner=is_owner,
            ),
            down_proj=TrainablePackedTernaryLinear.from_ternary_linear(
                expert.down_proj,
                device,
                is_owner=is_owner,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        h = torch.relu(h) ** 2
        return self.down_proj(h)

    def dequantize_up(self) -> torch.Tensor:
        return self.up_proj.dequantize()

    def dequantize_down(self) -> torch.Tensor:
        return self.down_proj.dequantize()

    def repack_from_master(self, h2d_stream: torch.cuda.Stream):
        self.up_proj.repack_from_master(h2d_stream)
        self.down_proj.repack_from_master(h2d_stream)


# ── Async gradient pipeline: batch D2H + CPU optimizer + repack ────────


class ExpertGradientPipeline:
    """Async pipeline for CPU-side expert optimization.

    Gradient flow (per step with grad_accum_steps micro-batches):
      For each micro-batch:
        1. Forward: MoE layer dequantizes experts, wraps via _BatchOwnedSTE
        2. Backward: add_() into per-layer GPU staging on dedicated stream
        3. commit_staging(): sync staging stream with default stream
      After all micro-batches:
        4. step_async(): reduce(dst=0) on staging → D2H → CPU AdamW → repack → H2D

    Staging IS the accumulator: backward add_() accumulates across micro-batches.
    No per-expert _grad_buf needed — saves ~90GB VRAM.
    """

    def __init__(
        self,
        experts: list[TrainablePackedTernaryExpertMLP],
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        process_group=None,
        moe_layers=None,
        defer_batch_ste: bool = False,
        is_owner: bool = True,
        use_fp4_execution_cache: bool = True,
        pack_every_step: bool = False,
        optimizer_device: str = "cpu",
        gpu_optimizer: str = "adamw8bit",
    ):
        self._experts = experts
        self._device = device
        self._process_group = process_group
        self._moe_layers = moe_layers or []
        self._is_owner = is_owner
        self._use_fp4_execution_cache = use_fp4_execution_cache
        self._pack_every_step = pack_every_step
        self._expert_optimizer_device = optimizer_device.lower()
        self._expert_gpu_optimizer = gpu_optimizer.lower()
        self._gpu_grad_mode = os.environ.get(
            "MESH_EXPERT_GPU_GRAD_MODE",
            "snapshot",
        ).lower()
        self._release_staging_after_step = os.environ.get(
            "MESH_RELEASE_EXPERT_STAGING_AFTER_STEP", "1"
        ).lower() in ("1", "true", "yes", "on")
        self._rolling_cache_enabled = use_fp4_execution_cache and os.environ.get(
            "MESH_DEEPGEMM_ROLLING_CACHE", "0"
        ).lower() in ("1", "true", "yes", "on")
        if self._rolling_cache_enabled:
            os.environ["MESH_DEEPGEMM_DOUBLE_BUFFER_CACHE"] = "1"

        self._linear_layers: list[TrainablePackedTernaryLinear] = []
        for expert in experts:
            self._linear_layers.append(expert.up_proj)
            self._linear_layers.append(expert.down_proj)

        _pin = os.environ.get("MESH_PIN_EXPERT_MEMORY", "1") == "1"

        # CPU AdamW optimizer — owner only (replicas get weights via broadcast)
        if (
            self._expert_optimizer_device == "gpu"
            and process_group is not None
            and dist.get_world_size(process_group) > 1
        ):
            logger.warning(
                "[expert-pipeline] GPU expert optimizer disabled for replicated "
                "DDP expert training; use EP/no expert reduce for GPU optimizer."
            )
            self._expert_optimizer_device = "cpu"
        self._expert_opt_on_gpu = self._expert_optimizer_device == "gpu"
        self._gpu_use_staging_grads = self._expert_opt_on_gpu and self._gpu_grad_mode in (
            "staging",
            "view",
            "views",
            "direct",
        )

        if is_owner:
            # Flatten master weights into per-layer contiguous buffers.
            # This lets AdamW operate on ~72 tensors instead of 11,520.
            self._flat_masters = []  # [(flat_up, flat_down), ...]
            self._flat_grads = []  # [(flat_grad_up, flat_grad_down), ...]
            self._flat_owned_ids = []  # [sorted owned_ids per moe layer]

            # Per-MoE-layer CPU staging for D2H after reduce
            self._cpu_staging = []

            for moe_layer in self._moe_layers:
                owned_ids = (
                    sorted(moe_layer._owned_experts)
                    if moe_layer._owned_experts is not None
                    else list(range(moe_layer.n_routed_experts))
                )
                self._flat_owned_ids.append(owned_ids)
                e0 = next(
                    (
                        moe_layer.experts[eid]
                        for eid in owned_ids
                        if moe_layer.experts[eid] is not None
                    ),
                    None,
                )
                if e0 is None:
                    self._flat_masters.append((None, None))
                    self._flat_grads.append((None, None))
                    self._cpu_staging.append((None, None))
                    continue

                n_owned = len(owned_ids)
                out_up, in_up = e0.up_proj.out_features, e0.up_proj.in_features
                out_down, in_down = e0.down_proj.out_features, e0.down_proj.in_features

                # Contiguous flat buffers. CPU preserves VRAM; GPU avoids D2H/CPU Adam/H2D.
                flat_device = device if self._expert_opt_on_gpu else torch.device("cpu")
                flat_pin = _pin and not self._expert_opt_on_gpu
                flat_kwargs = {"device": flat_device}
                if flat_pin:
                    flat_kwargs["pin_memory"] = True
                flat_up = torch.zeros(
                    n_owned,
                    out_up,
                    in_up,
                    dtype=torch.bfloat16,
                    **flat_kwargs,
                )
                flat_down = torch.zeros(
                    n_owned,
                    out_down,
                    in_down,
                    dtype=torch.bfloat16,
                    **flat_kwargs,
                )
                if self._gpu_use_staging_grads or not self._expert_opt_on_gpu:
                    flat_grad_up = None
                    flat_grad_down = None
                else:
                    flat_grad_up = torch.zeros_like(flat_up)
                    flat_grad_down = torch.zeros_like(flat_down)

                # Copy initial master weights into flat buffers and re-point views
                for i, eid in enumerate(owned_ids):
                    expert = moe_layer.experts[eid]
                    if expert is not None:
                        flat_up[i].copy_(expert.up_proj._master_weight)
                        flat_down[i].copy_(expert.down_proj._master_weight)
                        # Point individual master weights to views of flat buffer
                        expert.up_proj._master_weight = flat_up[i]
                        expert.down_proj._master_weight = flat_down[i]

                flat_up.requires_grad = False
                flat_down.requires_grad = False
                self._flat_masters.append((flat_up, flat_down))
                self._flat_grads.append((flat_grad_up, flat_grad_down))

                # CPU staging for D2H after reduce, stored in optimizer grad
                # layout so it can be assigned directly to flat_up/down.grad.
                # GPU staging is transposed during the copy:
                #   staging_up   (n_owned, in_up, out_up)     -> (n_owned, out_up, in_up)
                #   staging_down (n_owned, in_down, out_down) -> (n_owned, out_down, in_down)
                if self._expert_opt_on_gpu:
                    self._cpu_staging.append((None, None))
                else:
                    self._cpu_staging.append(
                        (
                            torch.zeros(
                                n_owned,
                                out_up,
                                in_up,
                                dtype=torch.bfloat16,
                                pin_memory=_pin,
                            ),
                            torch.zeros(
                                n_owned,
                                out_down,
                                in_down,
                                dtype=torch.bfloat16,
                                pin_memory=_pin,
                            ),
                        )
                    )

            # Build per-tensor optimizers for threaded parallel CPU AdamW.
            # A single AdamW on 72 flat tensors (~92GB masters + ~368GB Adam state)
            # is CPU memory bandwidth bound at ~80s. Splitting into per-tensor
            # optimizers and running them in parallel across CPU cores cuts this
            # proportionally to core count.
            self._opt_params = []
            self._per_tensor_optimizers = []
            _gpu_opt_cls = None
            if self._expert_opt_on_gpu and self._expert_gpu_optimizer == "adamw8bit":
                try:
                    import bitsandbytes as bnb

                    _gpu_opt_cls = bnb.optim.AdamW8bit
                except Exception as exc:
                    logger.warning(
                        "[expert-pipeline] bitsandbytes AdamW8bit unavailable "
                        f"({type(exc).__name__}: {exc}); falling back to torch AdamW"
                    )
            for flat_up, flat_down in self._flat_masters:
                if flat_up is not None:
                    self._opt_params.append(flat_up)
                    self._opt_params.append(flat_down)
                    for t in (flat_up, flat_down):
                        if _gpu_opt_cls is not None:
                            self._per_tensor_optimizers.append(
                                _gpu_opt_cls([t], lr=lr, weight_decay=weight_decay)
                            )
                        else:
                            self._per_tensor_optimizers.append(
                                torch.optim.AdamW(
                                    [t],
                                    lr=lr,
                                    weight_decay=weight_decay,
                                    foreach=False,
                                )
                            )

            # Legacy single optimizer kept for state_dict compat check only
            self._optimizer = None
        else:
            self._opt_params = []
            self._optimizer = None
            self._cpu_staging = None
            self._flat_masters = []
            self._flat_grads = []
            self._flat_owned_ids = []

        # H2D stream + event (for repack after optimizer step — owner only,
        # but allocated on all ranks for broadcast sync)
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._h2d_event = torch.cuda.Event()

        # Threading
        self._step_complete = threading.Event()
        self._step_complete.set()
        self._step_error: BaseException | None = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._needs_broadcast = False  # Set by step_async/load, cleared by wait/try_apply
        self._apply_pending = False  # Set by step_async, cleared by try_apply_completed
        self._rolling_cache_queue: list[int] = []
        self._rolling_cache_active: int | None = None
        self._rolling_cache_generation = 0
        self._rolling_cache_active_generation = 0
        self._rolling_cache_live_tensors: tuple[torch.Tensor, torch.Tensor] | None = None
        self._rolling_cache_lock = threading.Lock()

        # DDP gradient reduce: in-place dist.reduce() on staging tensors.
        # No packing/allreduce_buf needed — 72 NCCL calls (36 layers × 2 projections),
        # each ~1.34GB, well above the bandwidth-dominates threshold.
        self._world_size = dist.get_world_size(process_group) if process_group is not None else 1
        if self._world_size > 1 and self._process_group is not None:
            # Replicated DDP ranks receive packed buffers via broadcast, so packed
            # storage must stay current. EP passes process_group=None and can use
            # FP4 execution cache as the authoritative hot path.
            self._pack_every_step = True

        # Initialize batch STE infrastructure on MoE layers.
        # Deferred when DDP wrapping happens after pipeline creation — call
        # init_batch_ste() explicitly after DDP wrapping completes.
        if not defer_batch_ste:
            self._init_batch_ste()

        _role = "OWNER" if is_owner else "REPLICA"
        logger.info(
            f"ExpertGradientPipeline [{_role}]: {len(experts)} experts, "
            f"{len(self._linear_layers)} layers, lr={lr}, "
            f"opt_params={len(self._opt_params)} flat tensors, "
            f"world_size={self._world_size}, "
            f"moe_layers={len(self._moe_layers)}, "
            f"fp4_exec_cache={self._use_fp4_execution_cache}, "
            f"pack_every_step={self._pack_every_step}, "
            f"optimizer_device={self._expert_optimizer_device}, "
            f"gpu_optimizer={self._expert_gpu_optimizer}, "
            f"gpu_grad_mode={self._gpu_grad_mode}, "
            f"rolling_cache={self._rolling_cache_enabled}, "
            f"release_staging_after_step={self._release_staging_after_step} "
            f"(batch STE)"
        )

    def _init_batch_ste(self):
        """Initialize D2H stream, events, and dummy tensors on MoE layers."""
        for moe_layer in self._moe_layers:
            if moe_layer._d2h_stream is None:
                moe_layer._d2h_stream = torch.cuda.Stream(device=self._device)
                moe_layer._d2h_event = torch.cuda.Event()
                # Plain tensor (NOT nn.Parameter) — gives _BatchOwnedSTE a
                # requires_grad handle so backward is triggered. Not an
                # nn.Parameter to avoid DDP tracking and gradient reduction.
                moe_layer._batch_ste_dummy = torch.zeros(
                    1,
                    dtype=torch.bfloat16,
                    device=self._device,
                    requires_grad=True,
                )

    def commit_staging(self):
        """Sync staging stream with default stream (all on GPU).

        Called between micro-batches. Ensures staging add_() ops from backward
        complete before any subsequent read of staging buffers.
        Staging IS the accumulator now — no scatter needed.
        """
        for moe_layer in self._moe_layers:
            if not moe_layer._d2h_staging_dirty[0]:
                continue
            if moe_layer._d2h_staging_up is None:
                continue
            torch.cuda.current_stream().wait_event(moe_layer._d2h_event)
            moe_layer._d2h_staging_dirty[0] = False

    def step_async(self, *, require_no_drop: bool = False) -> bool:
        """Launch async optimizer step. Called after all backward passes.

        Commits final micro-batch staging, runs batched NCCL reduce(dst=0) on
        main thread (NCCL is not thread-safe — background thread ops deadlock
        with concurrent main thread collectives).

        Owner (rank 0): launches background thread for CPU AdamW + repack + H2D.
        Replicas: zero grad_bufs and return — weights arrive via broadcast in wait().

        If previous optimizer is still running, legacy callers still participate
        in NCCL reduce and discard the new gradients. Semantic-transaction callers
        set ``require_no_drop`` and fail closed before any collective instead.
        """
        import time as _time

        # Check if previous optimizer is still running BEFORE any collective.
        # All ranks see the same decision (replicas always have _step_complete set).
        _prev_running = not self._step_complete.is_set()
        if _prev_running:
            if require_no_drop:
                raise RuntimeError(
                    "owned-expert optimizer is still running; refusing to discard "
                    "a semantic expert event"
                )
            logger.warning("[expert-pipeline] Skipping step — previous optimizer still running")

        # Commit the last micro-batch's staging
        self.commit_staging()

        # In-place reduce on staging tensors (no allreduce_buf needed).
        # ALL ranks must participate — cannot skip this collective.
        # 72 NCCL calls (36 layers × 2 projections), each ~1.34GB.
        _t_reduce_0 = _time.monotonic()
        if self._world_size > 1 and self._process_group is not None:
            for moe_layer in self._moe_layers:
                staging_up = moe_layer._d2h_staging_up
                staging_down = moe_layer._d2h_staging_down
                if staging_up is None:
                    continue
                dist.reduce(
                    staging_up.view(-1),
                    dst=0,
                    op=dist.ReduceOp.AVG,
                    group=self._process_group,
                )
                dist.reduce(
                    staging_down.view(-1),
                    dst=0,
                    op=dist.ReduceOp.AVG,
                    group=self._process_group,
                )
        _t_reduce = (_time.monotonic() - _t_reduce_0) * 1000

        # Store timings for external collection
        self._last_reduce_ms = _t_reduce

        if _prev_running:
            # Skip D2H + optimizer launch. Zero staging to discard gradients.
            for moe_layer in self._moe_layers:
                if moe_layer._d2h_staging_up is not None:
                    moe_layer._d2h_staging_up.zero_()
                    moe_layer._d2h_staging_down.zero_()
            self._release_gpu_staging_if_enabled()
            return False

        self._step_error = None
        self._step_complete.clear()

        # Owner: copy reduced GPU staging → CPU staging unless the expert
        # optimizer itself is on GPU.
        _t_d2h_0 = _time.monotonic()
        if self._is_owner and not self._expert_opt_on_gpu:
            for moe_idx, moe_layer in enumerate(self._moe_layers):
                staging_up = moe_layer._d2h_staging_up
                staging_down = moe_layer._d2h_staging_down
                if staging_up is None:
                    continue
                self._cpu_staging[moe_idx][0].copy_(staging_up.transpose(1, 2))
                self._cpu_staging[moe_idx][1].copy_(staging_down.transpose(1, 2))
        _t_d2h = (_time.monotonic() - _t_d2h_0) * 1000
        self._last_d2h_ms = _t_d2h

        if self._is_owner and self._expert_opt_on_gpu and not self._gpu_use_staging_grads:
            for moe_idx, moe_layer in enumerate(self._moe_layers):
                staging_up = moe_layer._d2h_staging_up
                staging_down = moe_layer._d2h_staging_down
                if staging_up is None:
                    continue
                flat_grad_up, flat_grad_down = self._flat_grads[moe_idx]
                flat_grad_up.copy_(staging_up.transpose(1, 2))
                flat_grad_down.copy_(staging_down.transpose(1, 2))

        if not (self._is_owner and self._expert_opt_on_gpu and self._gpu_use_staging_grads):
            # Zero GPU staging on MAIN thread's default stream to avoid
            # race with next step's add_() (background thread uses per-thread stream).
            for moe_layer in self._moe_layers:
                if moe_layer._d2h_staging_up is not None:
                    moe_layer._d2h_staging_up.zero_()
                    moe_layer._d2h_staging_down.zero_()
            self._release_gpu_staging_if_enabled()

        if _t_reduce > 100 or _t_d2h > 100:
            logger.info(f"[expert-pipeline] step_async reduce={_t_reduce:.0f}ms d2h={_t_d2h:.0f}ms")

        # Mark that new weights will be available after optimizer completes
        self._needs_broadcast = True
        self._apply_pending = True

        # Replicas: signal completion — weights arrive via broadcast in try_apply_completed().
        if not self._is_owner:
            self._step_complete.set()
            return True

        if self._expert_opt_on_gpu and self._gpu_use_staging_grads:
            # Low-memory mode: use staging.transpose() views directly as grads.
            # The next backward cannot reuse staging until the optimizer has read
            # it, so run this worker inline and clear staging immediately after.
            self._step_worker()
            for moe_layer in self._moe_layers:
                if moe_layer._d2h_staging_up is not None:
                    moe_layer._d2h_staging_up.zero_()
                    moe_layer._d2h_staging_down.zero_()
            self._release_gpu_staging_if_enabled()
        else:
            # Owner: background thread handles CPU/GPU optimizer + repack (no NCCL)
            self._thread = threading.Thread(target=self._step_worker, daemon=True)
            self._thread.start()
        return True

    def _release_gpu_staging_if_enabled(self) -> None:
        """Drop per-layer GPU staging tensors after their contents are consumed."""
        if not self._release_staging_after_step:
            return
        if self._expert_opt_on_gpu:
            return
        for moe_layer in self._moe_layers:
            moe_layer._d2h_staging_up = None
            moe_layer._d2h_staging_down = None
            moe_layer._d2h_staging_dirty[0] = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _mark_all_caches_dirty_for_rolling_rebuild(self) -> None:
        """Queue all MoE-layer FP4 caches for bounded async rebuild.

        This mode intentionally does not launch all layer rebuilds at once.
        try_apply_completed() advances the queue at pre-forward points, keeping
        at most one pending cache buffer resident.
        """
        if not self._rolling_cache_enabled or not self._use_fp4_execution_cache:
            return
        with self._rolling_cache_lock:
            self._rolling_cache_generation += 1
            self._rolling_cache_queue = [
                i
                for i, (flat_up, _flat_down) in enumerate(self._flat_masters)
                if flat_up is not None
            ]

    def _get_or_create_layer_cache(self, moe_layer):
        cache = getattr(moe_layer, "_deepgemm_cache", None)
        if cache is not None:
            return cache
        try:
            from mesh.participant.backends.spark_native.graph.moe_deepgemm import DeepGEMMExpertCache

            cache = DeepGEMMExpertCache()
            moe_layer._deepgemm_cache = cache
            return cache
        except ImportError:
            return None

    def _advance_rolling_cache_rebuilds(self) -> None:
        """Advance one bounded pending-cache rebuild if rolling mode is enabled."""
        if not self._rolling_cache_enabled or not self._use_fp4_execution_cache:
            return
        if not self._is_owner:
            return

        with self._rolling_cache_lock:
            active_idx = self._rolling_cache_active
            if active_idx is not None:
                cache = self._get_or_create_layer_cache(self._moe_layers[active_idx])
                if self._rolling_cache_active_generation != self._rolling_cache_generation:
                    if cache is not None and hasattr(cache, "discard_pending"):
                        cache.discard_pending(release_pending=True)
                elif cache is not None:
                    cache.swap_if_ready(release_pending=True)
                    if getattr(cache, "_rebuilding", False):
                        return
                self._rolling_cache_active = None
                self._rolling_cache_active_generation = 0
                self._rolling_cache_live_tensors = None

            while self._rolling_cache_queue:
                moe_idx = self._rolling_cache_queue.pop(0)
                moe_layer = self._moe_layers[moe_idx]
                flat_up, flat_down = self._flat_masters[moe_idx]
                if flat_up is None:
                    continue
                cache = self._get_or_create_layer_cache(moe_layer)
                if cache is None:
                    continue
                owned_ids = self._flat_owned_ids[moe_idx]

                if getattr(cache, "valid", False):
                    with torch.cuda.stream(self._h2d_stream):
                        gpu_up = flat_up.to(self._device, non_blocking=True)
                        gpu_down = flat_down.to(self._device, non_blocking=True)
                        cache.rebuild_from_projected_masters_async(
                            gpu_up,
                            gpu_down,
                            owned_ids,
                            moe_layer.n_routed_experts,
                        )
                        self._rolling_cache_active = moe_idx
                        self._rolling_cache_active_generation = self._rolling_cache_generation
                        self._rolling_cache_live_tensors = (gpu_up, gpu_down)
                        return

                # First build must be synchronous because forward has no valid
                # active cache to fall back to.
                gpu_up = flat_up.to(self._device, non_blocking=True)
                gpu_down = flat_down.to(self._device, non_blocking=True)
                cache.update_from_projected_masters(
                    gpu_up,
                    gpu_down,
                    owned_ids,
                    moe_layer.n_routed_experts,
                )
                del gpu_up, gpu_down

    def _drain_rolling_cache_rebuilds(self) -> None:
        """Synchronously finish bounded cache rebuilds for checkpoint/shutdown."""
        if not self._rolling_cache_enabled or not self._use_fp4_execution_cache:
            return
        if not self._is_owner:
            return

        while True:
            with self._rolling_cache_lock:
                active_idx = self._rolling_cache_active
                if active_idx is None and not self._rolling_cache_queue:
                    self._rolling_cache_live_tensors = None
                    return

                if active_idx is not None:
                    cache = self._get_or_create_layer_cache(self._moe_layers[active_idx])
                    if cache is not None:
                        if self._rolling_cache_active_generation == self._rolling_cache_generation:
                            cache.wait_ready(release_pending=True)
                        elif hasattr(cache, "discard_pending"):
                            cache.discard_pending(release_pending=True)
                    self._rolling_cache_active = None
                    self._rolling_cache_active_generation = 0
                    self._rolling_cache_live_tensors = None
                    continue

            self._advance_rolling_cache_rebuilds()

    def _step_worker(self):
        """Background: CPU AdamW → repack → H2D. No NCCL ops."""
        import time as _time

        try:
            if self._expert_opt_on_gpu:
                torch.cuda.set_device(self._device)

            # 1. Set .grad on flat buffers from staging.
            for moe_idx, moe_layer in enumerate(self._moe_layers):
                flat_grad_up, flat_grad_down = self._flat_grads[moe_idx]
                flat_up, flat_down = self._flat_masters[moe_idx]
                if flat_up is None:
                    continue
                # staging is (n_owned, d_in, hidden), flat master is (n_owned, out=hidden, in=d_in)
                if self._expert_opt_on_gpu:
                    if self._gpu_use_staging_grads:
                        staging_up = moe_layer._d2h_staging_up
                        staging_down = moe_layer._d2h_staging_down
                        if staging_up is None:
                            continue
                        flat_grad_up = staging_up.transpose(1, 2)
                        flat_grad_down = staging_down.transpose(1, 2)
                else:
                    cpu_up, cpu_down = self._cpu_staging[moe_idx]
                    if cpu_up is None:
                        continue
                    flat_grad_up = cpu_up
                    flat_grad_down = cpu_down
                flat_up.grad = flat_grad_up
                flat_down.grad = flat_grad_down

            _t_opt_0 = _time.monotonic()
            # Parallel per-tensor optimizer steps across CPU cores.
            # GIL releases during torch C++ ops, so threads run concurrently.
            import os

            _n_workers = (
                1
                if self._expert_opt_on_gpu
                else min(
                    len(self._per_tensor_optimizers),
                    int(os.environ.get("MESH_OPT_THREADS", "72")),
                )
            )

            def _opt_step(opt):
                opt.step()
                opt.zero_grad(set_to_none=True)

            if _n_workers == 1:
                for opt in self._per_tensor_optimizers:
                    _opt_step(opt)
            else:
                from concurrent.futures import ThreadPoolExecutor as _TPE

                with _TPE(max_workers=_n_workers) as pool:
                    list(pool.map(_opt_step, self._per_tensor_optimizers))
            _t_opt = (_time.monotonic() - _t_opt_0) * 1000

            for flat_up, flat_down in self._flat_masters:
                if flat_up is not None:
                    flat_up.grad = None
                    flat_down.grad = None

            # 2. Upload masters once. The hot training execution path can build a
            # DeepGEMM FP4 cache directly from ternary-projected masters. Packed
            # ternary buffers are updated only when requested; checkpoint/wait
            # forces repack so final storage remains ternary.
            _t_repack_0 = _time.monotonic()
            _t_cache_0 = _time.monotonic()
            _double_buffer_cache = (
                self._use_fp4_execution_cache
                and os.environ.get("MESH_DEEPGEMM_DOUBLE_BUFFER_CACHE", "0") == "1"
                and not self._pack_every_step
                and not self._rolling_cache_enabled
            )
            _all_cache_rebuilds_pending = _double_buffer_cache

            with torch.cuda.stream(self._h2d_stream):
                for moe_idx, moe_layer in enumerate(self._moe_layers):
                    flat_up, flat_down = self._flat_masters[moe_idx]
                    if flat_up is None:
                        continue
                    owned_ids = self._flat_owned_ids[moe_idx]

                    if (
                        self._rolling_cache_enabled
                        and self._use_fp4_execution_cache
                        and not self._pack_every_step
                    ):
                        continue

                    # Upload flat master buffers to GPU (non-blocking from pinned memory)
                    # flat_up: (n_owned, out_up, in_up), flat_down: (n_owned, out_down, in_down)
                    gpu_up = flat_up.to(self._device, non_blocking=True)
                    gpu_down = flat_down.to(self._device, non_blocking=True)

                    if self._use_fp4_execution_cache and not self._rolling_cache_enabled:
                        cache = getattr(moe_layer, "_deepgemm_cache", None)
                        if cache is None:
                            try:
                                from mesh.participant.backends.spark_native.graph.moe_deepgemm import DeepGEMMExpertCache

                                cache = DeepGEMMExpertCache()
                                moe_layer._deepgemm_cache = cache
                            except ImportError:
                                cache = None
                        if cache is not None:
                            if _double_buffer_cache and getattr(cache, "valid", False):
                                cache.rebuild_from_projected_masters_async(
                                    gpu_up,
                                    gpu_down,
                                    owned_ids,
                                    moe_layer.n_routed_experts,
                                )
                            else:
                                _all_cache_rebuilds_pending = False
                                cache.update_from_projected_masters(
                                    gpu_up,
                                    gpu_down,
                                    owned_ids,
                                    moe_layer.n_routed_experts,
                                )

                    if self._pack_every_step:
                        self._pack_layer_from_gpu_masters(moe_layer, owned_ids, gpu_up, gpu_down)

                    del gpu_up, gpu_down

            self._h2d_event.record(self._h2d_stream)
            if self._rolling_cache_enabled and self._use_fp4_execution_cache:
                self._mark_all_caches_dirty_for_rolling_rebuild()
            self._last_cache_rebuilds_pending = _all_cache_rebuilds_pending

            _t_repack = (_time.monotonic() - _t_repack_0) * 1000
            _t_cache = (_time.monotonic() - _t_cache_0) * 1000

            # Cache invalidation moved to main thread (try_apply_completed)

            logger.info(
                f"[expert-pipeline] optimizer={_t_opt:.0f}ms fp4_cache/repack={_t_cache:.0f}ms"
            )
            self._last_optimizer_ms = _t_opt
            self._last_repack_ms = _t_repack

        except Exception as exc:
            self._step_error = exc
            logger.exception("ExpertGradientPipeline step failed")
        finally:
            self._step_complete.set()

    def _pack_layer_from_gpu_masters(
        self,
        moe_layer,
        owned_ids: list[int],
        gpu_up: torch.Tensor,
        gpu_down: torch.Tensor,
    ):
        """Project GPU master tensors to packed ternary expert buffers."""
        for proj_name, gpu_flat in (("up_proj", gpu_up), ("down_proj", gpu_down)):
            n_owned = gpu_flat.shape[0]
            out_f, in_f = gpu_flat.shape[1], gpu_flat.shape[2]
            alphas = gpu_flat.abs().float().reshape(n_owned, -1).mean(dim=1).clamp(min=1e-5)
            w_quant = (
                (gpu_flat.float() / alphas.view(n_owned, 1, 1))
                .round_()
                .clamp_(-1, 1)
                .to(torch.int8)
            )
            packed_2d = pack_ternary(w_quant.reshape(n_owned * out_f, in_f))
            packed_3d = packed_2d.reshape(n_owned, out_f, -1)

            for i, eid in enumerate(owned_ids):
                expert = moe_layer.experts[eid]
                if expert is None:
                    continue
                proj = getattr(expert, proj_name)
                proj.packed_w.copy_(packed_3d[i], non_blocking=True)
                proj.alpha.copy_(alphas[i], non_blocking=True)

    def refresh_execution_from_masters(self):
        """Refresh packed/FP4 execution buffers from current flat masters.

        Hierarchical Parallax local sync mutates the flat master buffers in
        place after local learners are averaged.  The hot forward path reads the
        FP4 execution cache, so it must be rebuilt from those averaged masters
        before the next forward.
        """
        if not self._is_owner:
            return
        if (
            self._rolling_cache_enabled
            and self._use_fp4_execution_cache
            and not self._pack_every_step
        ):
            self._mark_all_caches_dirty_for_rolling_rebuild()
            self._advance_rolling_cache_rebuilds()
            return
        with torch.cuda.stream(self._h2d_stream):
            for moe_idx, moe_layer in enumerate(self._moe_layers):
                flat_up, flat_down = self._flat_masters[moe_idx]
                if flat_up is None:
                    continue
                owned_ids = self._flat_owned_ids[moe_idx]
                gpu_up = (
                    flat_up
                    if flat_up.device.type == "cuda"
                    else flat_up.to(self._device, non_blocking=True)
                )
                gpu_down = (
                    flat_down
                    if flat_down.device.type == "cuda"
                    else flat_down.to(self._device, non_blocking=True)
                )

                if self._use_fp4_execution_cache:
                    cache = getattr(moe_layer, "_deepgemm_cache", None)
                    if cache is None:
                        try:
                            from mesh.participant.backends.spark_native.graph.moe_deepgemm import DeepGEMMExpertCache

                            cache = DeepGEMMExpertCache()
                            moe_layer._deepgemm_cache = cache
                        except ImportError:
                            cache = None
                    if cache is not None:
                        cache.update_from_projected_masters(
                            gpu_up,
                            gpu_down,
                            owned_ids,
                            moe_layer.n_routed_experts,
                        )

                if self._pack_every_step:
                    self._pack_layer_from_gpu_masters(moe_layer, owned_ids, gpu_up, gpu_down)

                if gpu_up is not flat_up:
                    del gpu_up
                if gpu_down is not flat_down:
                    del gpu_down
        self._h2d_event.record(self._h2d_stream)
        torch.cuda.current_stream(self._device).wait_event(self._h2d_event)

    def _repack_all_from_masters(self):
        """Synchronously refresh packed ternary buffers from CPU masters."""
        if not self._is_owner:
            return
        with torch.cuda.stream(self._h2d_stream):
            for moe_idx, moe_layer in enumerate(self._moe_layers):
                flat_up, flat_down = self._flat_masters[moe_idx]
                if flat_up is None:
                    continue
                gpu_up = flat_up.to(self._device, non_blocking=True)
                gpu_down = flat_down.to(self._device, non_blocking=True)
                self._pack_layer_from_gpu_masters(
                    moe_layer,
                    self._flat_owned_ids[moe_idx],
                    gpu_up,
                    gpu_down,
                )
                del gpu_up, gpu_down
        self._h2d_event.record(self._h2d_stream)

    def try_apply_completed(self):
        """Non-blocking: apply completed optimizer results if available.

        Called at pre-forward point. If background optimizer from previous step
        is done, apply its results (broadcast + FP4 rebuild). If not done,
        forward uses stale FP4 cache (one-step-old weights).

        IMPORTANT: The broadcast is a NCCL collective — all ranks must either
        enter or skip together. Owner checks _step_complete locally, then
        broadcasts the decision to replicas via a 1-element flag tensor.
        """
        import time as _time

        self._advance_rolling_cache_rebuilds()
        if not self._apply_pending:
            return  # No new weights pending

        # Multi-rank: coordinate apply decision via broadcast from owner (rank 0).
        # Owner checks if its background optimizer is done; replicas always have
        # _step_complete set (they set it immediately in step_async).
        # Without this coordination, replicas enter broadcast while owner skips → deadlock.
        _cache_rebuilds_pending = bool(getattr(self, "_last_cache_rebuilds_pending", False))

        if self._world_size > 1 and self._process_group is not None:
            _ready_flag = torch.zeros(1, dtype=torch.int32, device=self._device)
            if (
                self._is_owner
                and self._step_complete.is_set()
                and (_cache_rebuilds_pending or self._h2d_event.query())
            ):
                _ready_flag.fill_(1)
            dist.broadcast(_ready_flag, src=0, group=self._process_group)
            if _ready_flag.item() == 0:
                return  # Owner not ready — all ranks skip together
        else:
            # Single-rank: check directly
            if not self._step_complete.is_set():
                return
            if self._is_owner and not _cache_rebuilds_pending and not self._h2d_event.query():
                return
        self._raise_if_any_rank_failed()

        _t0 = _time.monotonic()

        # Owner: wait only when active buffers or packed weights were updated.
        if self._is_owner and not _cache_rebuilds_pending:
            torch.cuda.current_stream(self._device).wait_event(self._h2d_event)

        # Broadcast packed weights from owner to replicas (NCCL on main thread).
        _t_bcast = 0.0
        if self._needs_broadcast and self._world_size > 1 and self._process_group is not None:
            _tb0 = _time.monotonic()
            self._broadcast_packed_weights()
            _t_bcast = (_time.monotonic() - _tb0) * 1000
        self._needs_broadcast = False

        # Rebuild FP4/FP8 caches into pending buffer (all ranks).
        # Do NOT invalidate — active buffer stays valid for forward to use.
        # swap_if_ready() in forward will swap in the rebuilt buffer non-blockingly.
        _tr0 = _time.monotonic()
        if not self._use_fp4_execution_cache:
            for moe_layer in self._moe_layers:
                cache = getattr(moe_layer, "_deepgemm_cache", None)
                if cache is not None:
                    owned_mask_list = [False] * moe_layer.n_routed_experts
                    owned_set = moe_layer._owned_experts or range(moe_layer.n_routed_experts)
                    for eid in owned_set:
                        owned_mask_list[eid] = True
                    cache.rebuild_async(
                        moe_layer.experts,
                        moe_layer.n_routed_experts,
                        owned_mask=owned_mask_list,
                    )
        _t_rebuild = (_time.monotonic() - _tr0) * 1000

        self._apply_pending = False
        self._advance_rolling_cache_rebuilds()

        _t_total = (_time.monotonic() - _t0) * 1000

        # Store timings for external collection (trainer W&B logging)
        self._last_wait_ms = 0.0  # No blocking wait anymore
        self._last_broadcast_ms = _t_bcast
        self._last_rebuild_ms = _t_rebuild

        if _t_total > 100 or _t_bcast > 100 or _t_rebuild > 50:
            logger.info(
                f"[expert-pipeline] apply={_t_total:.0f}ms broadcast={_t_bcast:.0f}ms "
                f"fp8_rebuild={_t_rebuild:.0f}ms"
            )

    def wait(self):
        """Block until pipeline completes, sync CUDA streams, broadcast weights.

        Used for checkpointing and shutdown where we must ensure consistency.
        Normal training loop uses try_apply_completed() instead.
        """
        import time as _time

        _t0 = _time.monotonic()
        self._step_complete.wait()
        self._raise_if_any_rank_failed()
        _t_wait = (_time.monotonic() - _t0) * 1000

        if self._is_owner:
            torch.cuda.current_stream(self._device).wait_event(self._h2d_event)
            self._drain_rolling_cache_rebuilds()
            if not self._pack_every_step:
                self._repack_all_from_masters()
                torch.cuda.current_stream(self._device).wait_event(self._h2d_event)

        # Broadcast packed weights from owner to replicas (NCCL on main thread).
        _t_bcast = 0.0
        if self._needs_broadcast and self._world_size > 1 and self._process_group is not None:
            _tb0 = _time.monotonic()
            self._broadcast_packed_weights()
            _t_bcast = (_time.monotonic() - _tb0) * 1000
            self._needs_broadcast = False

        # Rebuild caches synchronously (checkpoint path — must be consistent)
        if not self._use_fp4_execution_cache:
            for moe_layer in self._moe_layers:
                cache = getattr(moe_layer, "_deepgemm_cache", None)
                if cache is not None:
                    owned_mask_list = [False] * moe_layer.n_routed_experts
                    owned_set = moe_layer._owned_experts or range(moe_layer.n_routed_experts)
                    for eid in owned_set:
                        owned_mask_list[eid] = True
                    cache.rebuild_async(
                        moe_layer.experts,
                        moe_layer.n_routed_experts,
                        owned_mask=owned_mask_list,
                    )
                    cache.wait_ready()

        # Store timings
        self._last_wait_ms = _t_wait
        self._last_broadcast_ms = _t_bcast

        if _t_wait > 100 or _t_bcast > 100:
            logger.info(f"[expert-pipeline] wait={_t_wait:.0f}ms broadcast={_t_bcast:.0f}ms")

    def raise_if_failed(self) -> None:
        """Surface background optimizer failures on the training thread."""

        if self._step_error is not None:
            raise RuntimeError("owned-expert optimizer/repack failed") from self._step_error

    def _raise_if_any_rank_failed(self) -> None:
        """Propagate the owner worker's failure before entering later collectives."""

        if self._world_size <= 1 or self._process_group is None:
            self.raise_if_failed()
            return
        failed = torch.tensor(
            [1 if self._is_owner and self._step_error is not None else 0],
            dtype=torch.int32,
            device=self._device,
        )
        dist.broadcast(failed, src=0, group=self._process_group)
        if int(failed.item()) != 0:
            if self._is_owner:
                self.raise_if_failed()
            raise RuntimeError("owned-expert optimizer/repack failed on owner rank")

    def get_timings(self) -> dict[str, float]:
        """Return last step's pipeline timings for W&B/logging."""
        return {
            "reduce_ms": getattr(self, "_last_reduce_ms", 0.0),
            "d2h_ms": getattr(self, "_last_d2h_ms", 0.0),
            "wait_ms": getattr(self, "_last_wait_ms", 0.0),
            "broadcast_ms": getattr(self, "_last_broadcast_ms", 0.0),
            "fp8_rebuild_ms": getattr(self, "_last_rebuild_ms", 0.0),
            "optimizer_ms": getattr(self, "_last_optimizer_ms", 0.0),
            "repack_ms": getattr(self, "_last_repack_ms", 0.0),
        }

    def _broadcast_packed_weights(self):
        """Broadcast packed_w and alpha from rank 0 to all replicas.

        Uses a single flat buffer per MoE layer to minimize NCCL calls.
        Previously did 23,040 individual broadcasts for parallax-176b —
        now does 36 (one per MoE layer, packed_w only; alpha broadcast separately).
        """
        # Broadcast all packed_w tensors in batched flat buffers per MoE layer.
        # Alpha values are tiny scalars — batch them into one tensor per layer.
        for moe_layer in self._moe_layers:
            owned_ids = moe_layer._owned_expert_ids or []
            if not owned_ids:
                continue

            # Collect packed_w and alpha tensors for this layer
            packed_w_list = []
            alpha_list = []
            for eid in owned_ids:
                expert = moe_layer.experts[eid]
                if expert is None:
                    continue
                for proj in (expert.up_proj, expert.down_proj):
                    packed_w_list.append(proj.packed_w.view(-1))
                    alpha_list.append(proj.alpha.view(-1))

            if not packed_w_list:
                continue

            # Flatten into single buffers and broadcast
            flat_packed = torch.cat(packed_w_list)
            flat_alpha = torch.cat(alpha_list)
            dist.broadcast(flat_packed, src=0, group=self._process_group)
            dist.broadcast(flat_alpha, src=0, group=self._process_group)

            # Scatter back to individual tensors
            offset = 0
            alpha_offset = 0
            for eid in owned_ids:
                expert = moe_layer.experts[eid]
                if expert is None:
                    continue
                for proj in (expert.up_proj, expert.down_proj):
                    n = proj.packed_w.numel()
                    proj.packed_w.view(-1).copy_(flat_packed[offset : offset + n])
                    offset += n
                    an = proj.alpha.numel()
                    proj.alpha.view(-1).copy_(flat_alpha[alpha_offset : alpha_offset + an])
                    alpha_offset += an

    def zero_accum(self):
        """Zero GPU staging accumulators. Call on OOM to discard partial grads."""
        for moe_layer in self._moe_layers:
            if moe_layer._d2h_staging_up is not None:
                # Wait for any outstanding staging adds on d2h_stream
                if moe_layer._d2h_staging_dirty[0] and moe_layer._d2h_event is not None:
                    torch.cuda.current_stream().wait_event(moe_layer._d2h_event)
                    moe_layer._d2h_staging_dirty[0] = False
                moe_layer._d2h_staging_up.zero_()
                moe_layer._d2h_staging_down.zero_()

    def shutdown(self):
        self._shutdown = True
        if self._thread is not None:
            self._thread.join(timeout=30)

    def state_dict(self) -> dict:
        if not self._is_owner:
            return {}
        # Save flat buffers directly (backward-compatible key format)
        masters = {}
        idx = 0
        for flat_up, flat_down in self._flat_masters:
            if flat_up is None:
                continue
            for i in range(flat_up.shape[0]):
                masters[f"master_{idx}"] = flat_up[i].clone()
                idx += 1
                masters[f"master_{idx}"] = flat_down[i].clone()
                idx += 1
        # Save per-tensor optimizer states
        opt_states = [opt.state_dict() for opt in self._per_tensor_optimizers]
        return {
            "optimizer_per_tensor": opt_states,
            "masters": masters,
        }

    def load_state_dict(self, state_dict: dict):
        if not self._is_owner:
            return

        # Load per-tensor optimizer states (or skip if legacy/mismatched)
        per_tensor_states = state_dict.get("optimizer_per_tensor", None)
        legacy_opt = state_dict.get("optimizer", None)
        if per_tensor_states is not None and len(per_tensor_states) == len(
            self._per_tensor_optimizers
        ):
            for opt, st in zip(self._per_tensor_optimizers, per_tensor_states):
                opt.load_state_dict(st)
        elif per_tensor_states is not None:
            logger.warning(
                f"[expert-pipeline] Per-tensor optimizer count mismatch: "
                f"checkpoint={len(per_tensor_states)}, current={len(self._per_tensor_optimizers)}. "
                f"Reinitializing Adam state."
            )
        elif legacy_opt is not None:
            logger.warning(
                "[expert-pipeline] Legacy single-optimizer checkpoint detected. "
                "Reinitializing Adam state (momentum/variance reset)."
            )

        masters = state_dict.get("masters", {})

        # Load into flat buffers and re-point views
        idx = 0
        for moe_idx, (flat_up, flat_down) in enumerate(self._flat_masters):
            if flat_up is None:
                continue
            owned_ids = self._flat_owned_ids[moe_idx]
            for i, eid in enumerate(owned_ids):
                up_key = f"master_{idx}"
                if up_key in masters:
                    flat_up[i].copy_(masters[up_key])
                idx += 1
                down_key = f"master_{idx}"
                if down_key in masters:
                    flat_down[i].copy_(masters[down_key])
                idx += 1
                # Re-point expert views (in case they were lost)
                expert = self._moe_layers[moe_idx].experts[eid]
                if expert is not None:
                    expert.up_proj._master_weight = flat_up[i]
                    expert.down_proj._master_weight = flat_down[i]

        # Repack all experts from updated flat buffers
        for expert in self._experts:
            expert.repack_from_master(self._h2d_stream)
        self._h2d_event.record(self._h2d_stream)


def convert_experts_to_trainable_packed(
    model: nn.Module,
    device: torch.device,
    is_owner: bool = True,
) -> list[TrainablePackedTernaryExpertMLP]:
    """Convert all owned TernaryExpertMLP to TrainablePackedTernaryExpertMLP.

    Args:
        is_owner: If True (rank 0), allocate master weights + optimizer.
                  If False (replicas), only allocate grad_bufs for D2H staging.

    Returns list of converted experts.
    """
    from mesh.participant.backends.spark_native.graph.moe import MoELayer
    from mesh.participant.backends.spark_native.graph.ternary_expert import TernaryExpertMLP

    converted_experts = []
    n_converted = 0
    n_skipped = 0

    for layer in model.layers:
        if not isinstance(layer, MoELayer):
            continue
        for i in range(layer.n_routed_experts):
            expert = layer.experts[i]
            if expert is None:
                continue
            if isinstance(expert, TernaryExpertMLP):
                if next(expert.parameters()).device != device:
                    expert = expert.to(device)
                packed = TrainablePackedTernaryExpertMLP.from_ternary_expert(
                    expert,
                    device,
                    is_owner=is_owner,
                )
                layer.experts[i] = packed
                converted_experts.append(packed)
                del expert
                n_converted += 1
            else:
                n_skipped += 1

    _role = "OWNER" if is_owner else "REPLICA"
    logger.info(
        f"Converted {n_converted} experts to trainable packed ternary [{_role}] "
        f"(skipped {n_skipped})"
    )

    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return converted_experts
