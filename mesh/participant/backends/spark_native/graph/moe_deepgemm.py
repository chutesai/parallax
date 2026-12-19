"""DeepGEMM-accelerated MoE forward+backward using grouped GEMM.

Replaces the per-expert Python loop with grouped GEMM kernel calls,
dispatching all routed experts in a single GPU kernel launch. Uses DeepSeek's
DeepGEMM library for matrix multiplication with fine-grained scaling.

On Blackwell (SM10+): FP8 activations x FP4 weights via
m_grouped_fp8_fp4_gemm_nt_contiguous. For ternary experts {-α,0,+α}, FP4
is essentially lossless (values map exactly to FP4 E2M1 {-6,0,+6}).
~47% VRAM savings on weight cache vs FP8.

On Hopper (SM9): FP8 activations x FP8 weights via
m_grouped_fp8_gemm_nt_contiguous.

Forward and backward use NT layout (A @ B^T). The backward pass uses
pre-transposed weight caches. Memory-efficient backward: only sorted_input
and bookkeeping tensors are saved; up_output and down_output are recomputed
in backward (2 extra GEMMs per layer).

Requires: SM90+ GPU (H100/H200/B300), deep_gemm package installed from source
(https://github.com/deepseek-ai/DeepGEMM).
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    import deep_gemm

    HAS_DEEPGEMM = True
except ImportError:
    HAS_DEEPGEMM = False


_USE_UE8M0: bool | None = None
_OWNED_DW_CHUNK = int(os.getenv("MESH_DEEPGEMM_OWNED_DW_CHUNK", "8"))
_USE_FP4: bool | None = None
_FP4_GRAN_K: int = int(
    os.getenv("MESH_DEEPGEMM_FP4_GRAN_K", "128")
)  # FP4 scale factor granularity (elements per scale group)
_CACHE_EXPERT_CHUNK: int = int(os.getenv("MESH_DEEPGEMM_CACHE_EXPERT_CHUNK", "16"))


def _sm120_enabled_by_default() -> bool:
    """Return whether to route RTX Blackwell SM120 through DeepGEMM SM10 recipes."""
    if os.getenv("MESH_DEEPGEMM_DISABLE_SM120", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    val = os.getenv("MESH_DEEPGEMM_ALLOW_SM120")
    if val is None:
        return True
    return val.lower() in ("1", "true", "yes", "on")


def deepgemm_grouped_gemm_supported() -> bool:
    """Return whether current DeepGEMM grouped GEMM recipes support this GPU."""
    if not HAS_DEEPGEMM or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major == 12:
        return _sm120_enabled_by_default()
    return major in (9, 10)


def _use_ue8m0() -> bool:
    """Blackwell (SM10.x) requires UE8M0 microscaling for FP8; Hopper uses E4M3."""
    global _USE_UE8M0
    if _USE_UE8M0 is None:
        if not torch.cuda.is_available():
            _USE_UE8M0 = False
        else:
            major, _ = torch.cuda.get_device_capability()
            # DeepGEMM's Blackwell kernels use UE8M0 microscaling. RTX PRO 6000
            # reports SM12 but current CUDA 13 DeepGEMM builds expose compatible
            # FP8/FP4 entry points, so enable it unless explicitly disabled.
            _USE_UE8M0 = major == 10 or (major == 12 and _sm120_enabled_by_default())
    return _USE_UE8M0


def _use_tma_packed_activation_scales() -> bool:
    """Emit SM100/SM120 activation scales in DeepGEMM's final TMA layout."""
    return _use_ue8m0() and os.getenv(
        "MESH_DEEPGEMM_FUSED_TMA_ACTIVATION_SCALES", "0"
    ).lower() in ("1", "true", "yes", "on")


def _cast_activation_to_fp8(
    x: torch.Tensor,
    *,
    gran_k: int = _FP4_GRAN_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused activation cast, including final packed UE8M0 scale layout."""
    if _use_tma_packed_activation_scales():
        try:
            from mesh.participant.backends.spark_native.graph.triton_fp8 import tensor_to_fp8

            fused = tensor_to_fp8(
                x,
                use_ue8m0=True,
                gran_k=gran_k,
                tma_packed_scales=True,
            )
            if fused is not None:
                return fused
        except Exception:
            pass
    return deep_gemm.per_token_cast_to_fp8(
        x,
        use_ue8m0=_use_ue8m0(),
        gran_k=gran_k,
    )


def _use_fp4() -> bool:
    """FP4 weight quantization available on Blackwell (SM10.x) via DeepGEMM FP8xFP4 GEMMs."""
    global _USE_FP4
    if _USE_FP4 is None:
        if not torch.cuda.is_available():
            _USE_FP4 = False
        else:
            major, _ = torch.cuda.get_device_capability()
            _USE_FP4 = (major == 10 or (major == 12 and _sm120_enabled_by_default())) and hasattr(
                deep_gemm, "m_grouped_fp8_fp4_gemm_nt_contiguous"
            )
    return _USE_FP4


class _BufferSet:
    """Bundle of FP4/FP8 cache tensors + metadata."""

    __slots__ = (
        "up",
        "up_sc",
        "down",
        "down_sc",
        "up_t",
        "up_t_sc",
        "down_t",
        "down_t_sc",
        "g2l",
        "g2l_tensor",
        "use_fp4",
        "fp4_gran_k",
    )

    def __init__(self):
        self.up = self.up_sc = self.down = self.down_sc = None
        self.up_t = self.up_t_sc = self.down_t = self.down_t_sc = None
        self.g2l = {}
        self.g2l_tensor = None
        self.use_fp4 = False
        self.fp4_gran_k = _FP4_GRAN_K


class DeepGEMMExpertCache:
    """Caches quantized expert weights for grouped GEMM.

    On Blackwell (SM10+), uses FP4 weights with FP8 activations via
    m_grouped_fp8_fp4_gemm_nt_contiguous. On Hopper (SM9), uses FP8 weights
    via m_grouped_fp8_gemm_nt_contiguous.

    For ternary experts {-α, 0, +α}, FP4 is essentially lossless: the three
    values map exactly to FP4 E2M1 codes {-6, 0, +6} after per-row scaling.

    Stores both forward (original) and backward (transposed) weights.
    SM90 only supports NT (A @ B^T), so backward dX requires B = W^T cast
    separately (block scaling is not transpose-invariant).

    Double-buffered: active buffer serves forward/backward while pending buffer
    rebuilds in the background. swap_if_ready() atomically swaps when done.

    Call invalidate() after expert weight updates (e.g., inject_expert).
    """

    def __init__(self):
        self._active_buf = _BufferSet()
        self._pending_buf = _BufferSet()

        # Public attributes point to active buffer (backward compat)
        self.up_fp8 = None
        self.up_scales = None
        self.down_fp8 = None
        self.down_scales = None
        self.up_t_fp8 = None
        self.up_t_scales = None
        self.down_t_fp8 = None
        self.down_t_scales = None
        self.valid = False
        self.use_fp4 = False
        self.fp4_gran_k = _FP4_GRAN_K
        self.global_to_local = {}
        self._g2l_tensor = None

        # Async rebuild state
        self._rebuild_stream: torch.cuda.Stream | None = None
        self._rebuild_event: torch.cuda.Event | None = None
        self._rebuilding = False  # True while async rebuild in progress

    def _pretransform_fp4_scale_set(
        self,
        tensors: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Cache grouped weight scales in DeepGEMM's TMA-ready layout.

        The generic API otherwise transposes and packs the same immutable
        weight scales before every forward, recompute, and dgrad GEMM. FAA
        weights are frozen for a full window, so pay that conversion once at
        cache rebuild and pass the resulting INT/UE8M0 tensors through.
        """
        if os.getenv("MESH_DEEPGEMM_PRETRANSFORM_WEIGHT_SCALES", "0").lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return tensors
        if torch.cuda.get_device_capability()[0] != 12:
            return tensors

        up, up_sc, down, down_sc, up_t, up_t_sc, down_t, down_t_sc = tensors

        def transform(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
            groups = int(data.shape[0])
            n = int(data.shape[1])
            k = int(data.shape[2]) * 2
            return deep_gemm.transform_sf_into_required_layout(
                scales,
                n,
                k,
                (1, self.fp4_gran_k),
                num_groups=groups,
            )

        return (
            up,
            transform(up, up_sc),
            down,
            transform(down, down_sc),
            up_t,
            transform(up_t, up_t_sc),
            down_t,
            transform(down_t, down_t_sc),
        )

    def _populate_from_stacked(
        self,
        all_up: torch.Tensor,
        all_down: torch.Tensor,
        cached_global_ids: list[int],
        n_routed_experts: int,
        target: _BufferSet | None = None,
    ):
        """Populate cache from already-projected BF16 weights.

        all_up/all_down are dense execution weights in module layout:
          up:   (E, intermediate, d_model)
          down: (E, d_model, intermediate)

        This avoids packed-ternary unpack/dequant in the hot training path.
        """
        if not cached_global_ids:
            if target is None:
                self.valid = False
            return

        ue8m0 = _use_ue8m0()
        fp4 = _use_fp4()
        gran_k = self.fp4_gran_k
        up_list, up_sc = [], []
        down_list, down_sc = [], []
        up_t_list, up_t_sc = [], []
        down_t_list, down_t_sc = [], []

        all_up = all_up.bfloat16().contiguous()
        all_down = all_down.bfloat16().contiguous()
        n_experts_cached = all_up.shape[0]
        all_up.shape[1]
        all_up.shape[2]
        all_down.shape[1]
        all_down.shape[2]

        if fp4:
            (
                stacked_up,
                stacked_up_sc,
                stacked_down,
                stacked_down_sc,
                stacked_up_t,
                stacked_up_t_sc,
                stacked_down_t,
                stacked_down_t_sc,
            ) = self._pack_fp4_stacked_chunked(all_up, all_down, ue8m0=ue8m0, gran_k=gran_k)
        else:
            for i in range(n_experts_cached):
                w_up = all_up[i]
                w_down = all_down[i]
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up, use_ue8m0=ue8m0)
                up_list.append(fp8_w)
                up_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_down, use_ue8m0=ue8m0)
                down_list.append(fp8_w)
                down_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up.t().contiguous(), use_ue8m0=ue8m0)
                up_t_list.append(fp8_w)
                up_t_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(
                    w_down.t().contiguous(), use_ue8m0=ue8m0
                )
                down_t_list.append(fp8_w)
                down_t_sc.append(sc)

            stacked_up = torch.stack(up_list)
            stacked_up_sc = torch.stack(up_sc)
            stacked_down = torch.stack(down_list)
            stacked_down_sc = torch.stack(down_sc)
            stacked_up_t = torch.stack(up_t_list)
            stacked_up_t_sc = torch.stack(up_t_sc)
            stacked_down_t = torch.stack(down_t_list)
            stacked_down_t_sc = torch.stack(down_t_sc)

        if fp4:
            (
                stacked_up,
                stacked_up_sc,
                stacked_down,
                stacked_down_sc,
                stacked_up_t,
                stacked_up_t_sc,
                stacked_down_t,
                stacked_down_t_sc,
            ) = self._pretransform_fp4_scale_set(
                (
                    stacked_up,
                    stacked_up_sc,
                    stacked_down,
                    stacked_down_sc,
                    stacked_up_t,
                    stacked_up_t_sc,
                    stacked_down_t,
                    stacked_down_t_sc,
                )
            )

        g2l = {g: layer_idx for layer_idx, g in enumerate(cached_global_ids)}
        device = stacked_up.device
        g2l_tensor = torch.full((n_routed_experts,), -1, dtype=torch.long, device=device)
        for g, layer_idx in g2l.items():
            g2l_tensor[g] = layer_idx

        buf = target if target is not None else self._active_buf
        buf.up = stacked_up
        buf.up_sc = stacked_up_sc
        buf.down = stacked_down
        buf.down_sc = stacked_down_sc
        buf.up_t = stacked_up_t
        buf.up_t_sc = stacked_up_t_sc
        buf.down_t = stacked_down_t
        buf.down_t_sc = stacked_down_t_sc
        buf.g2l = g2l
        buf.g2l_tensor = g2l_tensor
        buf.use_fp4 = fp4
        buf.fp4_gran_k = gran_k

        if target is None:
            self._publish_active()
            self.valid = True

    def _pack_fp4_stacked_chunked(
        self,
        all_up: torch.Tensor,
        all_down: torch.Tensor,
        *,
        ue8m0: bool,
        gran_k: int,
    ) -> tuple[torch.Tensor, ...]:
        """Pack stacked expert tensors into FP4 cache using bounded scratch.

        DeepGEMM's Python FP4 helper creates temporary scaled/coded tensors as
        large as its input. Packing all local experts at once can OOM at the
        model-size frontier. Chunking along the expert axis keeps tensor-core
        execution format identical while bounding transient memory.
        """
        n_experts = all_up.shape[0]
        inter_size = all_up.shape[1]
        d_model = all_up.shape[2]
        d_model_down = all_down.shape[1]
        inter_down = all_down.shape[2]
        chunk = max(1, min(_CACHE_EXPERT_CHUNK, n_experts))

        stacked_up = stacked_up_sc = None
        stacked_down = stacked_down_sc = None
        stacked_up_t = stacked_up_t_sc = None
        stacked_down_t = stacked_down_t_sc = None

        def _ensure(dst, shape, src):
            if dst is not None:
                return dst
            return torch.empty(shape, dtype=src.dtype, device=src.device)

        for start in range(0, n_experts, chunk):
            end = min(start + chunk, n_experts)
            up = all_up[start:end].contiguous()
            down = all_down[start:end].contiguous()
            n_chunk = end - start

            packed, scales = deep_gemm.per_token_cast_to_fp4(
                up.reshape(-1, d_model),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, inter_size, -1)
            scales = scales.reshape(n_chunk, inter_size, -1)
            stacked_up = _ensure(stacked_up, (n_experts, inter_size, packed.shape[-1]), packed)
            stacked_up_sc = _ensure(
                stacked_up_sc, (n_experts, inter_size, scales.shape[-1]), scales
            )
            stacked_up[start:end].copy_(packed)
            stacked_up_sc[start:end].copy_(scales)

            packed, scales = deep_gemm.per_token_cast_to_fp4(
                down.reshape(-1, inter_down),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, d_model_down, -1)
            scales = scales.reshape(n_chunk, d_model_down, -1)
            stacked_down = _ensure(
                stacked_down, (n_experts, d_model_down, packed.shape[-1]), packed
            )
            stacked_down_sc = _ensure(
                stacked_down_sc, (n_experts, d_model_down, scales.shape[-1]), scales
            )
            stacked_down[start:end].copy_(packed)
            stacked_down_sc[start:end].copy_(scales)

            up_t = up.transpose(1, 2).contiguous()
            packed, scales = deep_gemm.per_token_cast_to_fp4(
                up_t.reshape(-1, inter_size),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, d_model, -1)
            scales = scales.reshape(n_chunk, d_model, -1)
            stacked_up_t = _ensure(stacked_up_t, (n_experts, d_model, packed.shape[-1]), packed)
            stacked_up_t_sc = _ensure(
                stacked_up_t_sc, (n_experts, d_model, scales.shape[-1]), scales
            )
            stacked_up_t[start:end].copy_(packed)
            stacked_up_t_sc[start:end].copy_(scales)

            down_t = down.transpose(1, 2).contiguous()
            packed, scales = deep_gemm.per_token_cast_to_fp4(
                down_t.reshape(-1, d_model_down),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, inter_down, -1)
            scales = scales.reshape(n_chunk, inter_down, -1)
            stacked_down_t = _ensure(
                stacked_down_t, (n_experts, inter_down, packed.shape[-1]), packed
            )
            stacked_down_t_sc = _ensure(
                stacked_down_t_sc, (n_experts, inter_down, scales.shape[-1]), scales
            )
            stacked_down_t[start:end].copy_(packed)
            stacked_down_t_sc[start:end].copy_(scales)

        assert stacked_up is not None
        return (
            stacked_up,
            stacked_up_sc,
            stacked_down,
            stacked_down_sc,
            stacked_up_t,
            stacked_up_t_sc,
            stacked_down_t,
            stacked_down_t_sc,
        )

    def _populate_from_projected_masters_chunked(
        self,
        up_masters: torch.Tensor,
        down_masters: torch.Tensor,
        cached_global_ids: list[int],
        n_routed_experts: int,
        target: _BufferSet | None = None,
    ) -> None:
        """Project ternary masters and pack cache without full-size exec tensors."""
        if not cached_global_ids:
            if target is None:
                self.valid = False
            return

        ue8m0 = _use_ue8m0()
        fp4 = _use_fp4()
        if not fp4:
            up_alpha = up_masters.float().abs().reshape(up_masters.shape[0], -1).mean(dim=1)
            down_alpha = down_masters.float().abs().reshape(down_masters.shape[0], -1).mean(dim=1)
            up_alpha = up_alpha.clamp(min=1e-5).view(-1, 1, 1)
            down_alpha = down_alpha.clamp(min=1e-5).view(-1, 1, 1)
            up_exec = (up_masters.float() / up_alpha).round_().clamp_(-1, 1) * up_alpha
            down_exec = (down_masters.float() / down_alpha).round_().clamp_(-1, 1) * down_alpha
            self._populate_from_stacked(
                up_exec.bfloat16(),
                down_exec.bfloat16(),
                cached_global_ids,
                n_routed_experts,
                target=target,
            )
            return

        gran_k = self.fp4_gran_k
        n_experts = up_masters.shape[0]
        inter_size = up_masters.shape[1]
        d_model = up_masters.shape[2]
        d_model_down = down_masters.shape[1]
        inter_down = down_masters.shape[2]
        chunk = max(1, min(_CACHE_EXPERT_CHUNK, n_experts))

        stacked_up = stacked_up_sc = None
        stacked_down = stacked_down_sc = None
        stacked_up_t = stacked_up_t_sc = None
        stacked_down_t = stacked_down_t_sc = None

        def _ensure(dst, shape, src):
            if dst is not None:
                return dst
            return torch.empty(shape, dtype=src.dtype, device=src.device)

        for start in range(0, n_experts, chunk):
            end = min(start + chunk, n_experts)
            up = up_masters[start:end].float()
            down = down_masters[start:end].float()
            n_chunk = end - start

            up_alpha = up.abs().reshape(n_chunk, -1).mean(dim=1).clamp(min=1e-5).view(-1, 1, 1)
            down_alpha = down.abs().reshape(n_chunk, -1).mean(dim=1).clamp(min=1e-5).view(-1, 1, 1)
            up_exec = ((up / up_alpha).round_().clamp_(-1, 1) * up_alpha).bfloat16()
            down_exec = ((down / down_alpha).round_().clamp_(-1, 1) * down_alpha).bfloat16()

            packed, scales = deep_gemm.per_token_cast_to_fp4(
                up_exec.reshape(-1, d_model),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, inter_size, -1)
            scales = scales.reshape(n_chunk, inter_size, -1)
            stacked_up = _ensure(stacked_up, (n_experts, inter_size, packed.shape[-1]), packed)
            stacked_up_sc = _ensure(
                stacked_up_sc, (n_experts, inter_size, scales.shape[-1]), scales
            )
            stacked_up[start:end].copy_(packed)
            stacked_up_sc[start:end].copy_(scales)

            packed, scales = deep_gemm.per_token_cast_to_fp4(
                down_exec.reshape(-1, inter_down),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, d_model_down, -1)
            scales = scales.reshape(n_chunk, d_model_down, -1)
            stacked_down = _ensure(
                stacked_down, (n_experts, d_model_down, packed.shape[-1]), packed
            )
            stacked_down_sc = _ensure(
                stacked_down_sc, (n_experts, d_model_down, scales.shape[-1]), scales
            )
            stacked_down[start:end].copy_(packed)
            stacked_down_sc[start:end].copy_(scales)

            up_t = up_exec.transpose(1, 2).contiguous()
            packed, scales = deep_gemm.per_token_cast_to_fp4(
                up_t.reshape(-1, inter_size),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, d_model, -1)
            scales = scales.reshape(n_chunk, d_model, -1)
            stacked_up_t = _ensure(stacked_up_t, (n_experts, d_model, packed.shape[-1]), packed)
            stacked_up_t_sc = _ensure(
                stacked_up_t_sc, (n_experts, d_model, scales.shape[-1]), scales
            )
            stacked_up_t[start:end].copy_(packed)
            stacked_up_t_sc[start:end].copy_(scales)

            down_t = down_exec.transpose(1, 2).contiguous()
            packed, scales = deep_gemm.per_token_cast_to_fp4(
                down_t.reshape(-1, d_model_down),
                use_ue8m0=ue8m0,
                gran_k=gran_k,
            )
            packed = packed.reshape(n_chunk, inter_down, -1)
            scales = scales.reshape(n_chunk, inter_down, -1)
            stacked_down_t = _ensure(
                stacked_down_t, (n_experts, inter_down, packed.shape[-1]), packed
            )
            stacked_down_t_sc = _ensure(
                stacked_down_t_sc, (n_experts, inter_down, scales.shape[-1]), scales
            )
            stacked_down_t[start:end].copy_(packed)
            stacked_down_t_sc[start:end].copy_(scales)

        assert stacked_up is not None
        if fp4:
            (
                stacked_up,
                stacked_up_sc,
                stacked_down,
                stacked_down_sc,
                stacked_up_t,
                stacked_up_t_sc,
                stacked_down_t,
                stacked_down_t_sc,
            ) = self._pretransform_fp4_scale_set(
                (
                    stacked_up,
                    stacked_up_sc,
                    stacked_down,
                    stacked_down_sc,
                    stacked_up_t,
                    stacked_up_t_sc,
                    stacked_down_t,
                    stacked_down_t_sc,
                )
            )
        g2l = {g: layer_idx for layer_idx, g in enumerate(cached_global_ids)}
        device = stacked_up.device
        g2l_tensor = torch.full((n_routed_experts,), -1, dtype=torch.long, device=device)
        for g, layer_idx in g2l.items():
            g2l_tensor[g] = layer_idx

        buf = target if target is not None else self._active_buf
        buf.up = stacked_up
        buf.up_sc = stacked_up_sc
        buf.down = stacked_down
        buf.down_sc = stacked_down_sc
        buf.up_t = stacked_up_t
        buf.up_t_sc = stacked_up_t_sc
        buf.down_t = stacked_down_t
        buf.down_t_sc = stacked_down_t_sc
        buf.g2l = g2l
        buf.g2l_tensor = g2l_tensor
        buf.use_fp4 = fp4
        buf.fp4_gran_k = gran_k

        if target is None:
            self._publish_active()
            self.valid = True

    def update_from_projected_masters(
        self,
        up_masters: torch.Tensor,
        down_masters: torch.Tensor,
        cached_global_ids: list[int],
        n_routed_experts: int,
        target: _BufferSet | None = None,
    ):
        """Project continuous masters to ternary and encode as FP4/FP8 cache."""
        self._populate_from_projected_masters_chunked(
            up_masters,
            down_masters,
            cached_global_ids,
            n_routed_experts,
            target=target,
        )

    def rebuild_from_projected_masters_async(
        self,
        up_masters: torch.Tensor,
        down_masters: torch.Tensor,
        cached_global_ids: list[int],
        n_routed_experts: int,
        snapshot_masters: bool = False,
    ):
        """Kick off projected-master FP4/FP8 cache rebuild into pending buffer.

        This is the projected-master equivalent of rebuild_async(). It keeps the
        active cache valid for forward while the newly optimized masters are
        projected and packed on a background stream. Forward swaps with
        swap_if_ready() when the pending buffer is complete.
        """
        if os.environ.get("MESH_DEEPGEMM_DOUBLE_BUFFER_CACHE", "0") != "1" or not self.valid:
            self.update_from_projected_masters(
                up_masters,
                down_masters,
                cached_global_ids,
                n_routed_experts,
            )
            return

        device = up_masters.device
        if device.type != "cuda":
            self.update_from_projected_masters(
                up_masters,
                down_masters,
                cached_global_ids,
                n_routed_experts,
            )
            return

        if self._rebuild_stream is None:
            self._rebuild_stream = torch.cuda.Stream(device=device)
            self._rebuild_event = torch.cuda.Event()

        self._rebuild_stream.wait_stream(torch.cuda.current_stream(device))
        up_masters.record_stream(self._rebuild_stream)
        down_masters.record_stream(self._rebuild_stream)
        with torch.cuda.stream(self._rebuild_stream):
            if snapshot_masters:
                up_masters = up_masters.detach().clone()
                down_masters = down_masters.detach().clone()
                up_masters.record_stream(self._rebuild_stream)
                down_masters.record_stream(self._rebuild_stream)
            self.update_from_projected_masters(
                up_masters,
                down_masters,
                cached_global_ids,
                n_routed_experts,
                target=self._pending_buf,
            )
        self._rebuild_event.record(self._rebuild_stream)
        self._rebuilding = True

    def update(
        self,
        experts: nn.ModuleList,
        n_routed_experts: int | None = None,
        owned_mask: list[bool] | None = None,
        target: _BufferSet | None = None,
    ):
        """Quantize expert weights to FP8/FP4 with block scaling.

        Args:
            experts: ModuleList of experts (may contain None for non-owned).
            n_routed_experts: Total number of routed experts. If None, uses len(experts).
            owned_mask: If provided, only cache experts where owned_mask[i] is True.
            target: If provided, populate this _BufferSet instead of the active buffer.
                Used by rebuild_async() to populate the pending (back) buffer.
        """
        from mesh.participant.backends.spark_native.graph.expert import FP8ExpertMLP
        from mesh.participant.backends.spark_native.graph.ternary_expert import TernaryExpertMLP
        from mesh.participant.backends.spark_native.graph.trainable_packed_ternary import TrainablePackedTernaryExpertMLP

        if n_routed_experts is None:
            n_routed_experts = len(experts)

        ue8m0 = _use_ue8m0()
        fp4 = _use_fp4()
        gran_k = self.fp4_gran_k
        up_list, up_sc = [], []
        down_list, down_sc = [], []
        up_t_list, up_t_sc = [], []
        down_t_list, down_t_sc = [], []

        # Determine which experts to cache
        if owned_mask is not None:
            owned_indices = [i for i in range(n_routed_experts) if owned_mask[i]]
        else:
            owned_indices = list(range(n_routed_experts))

        # Collect bf16 weights from all owned experts
        cached_global_ids = []
        all_up_bf16 = []
        all_down_bf16 = []
        for global_idx in owned_indices:
            expert = experts[global_idx]
            if expert is None:
                continue

            if isinstance(expert, TrainablePackedTernaryExpertMLP):
                w_up = expert.dequantize_up()  # packed ternary → bf16
                w_down = expert.dequantize_down()
            elif isinstance(expert, FP8ExpertMLP):
                w_up = expert.dequantize_up()  # E4M3 → bf16
                w_down = expert.dequantize_down()
            elif isinstance(expert, TernaryExpertMLP):
                w_up = expert.up_proj._ternary_quantize(expert.up_proj.weight).data.bfloat16()
                w_down = expert.down_proj._ternary_quantize(expert.down_proj.weight).data.bfloat16()
            else:
                w_up = expert.up_proj.weight.data.bfloat16()
                w_down = expert.down_proj.weight.data.bfloat16()

            all_up_bf16.append(w_up)
            all_down_bf16.append(w_down)
            cached_global_ids.append(global_idx)

        if not all_up_bf16:
            if target is None:
                self.valid = False
            return

        # Stack all experts into (E, rows, cols) tensors
        all_up = torch.stack(all_up_bf16)  # (E, inter, d_model)
        all_down = torch.stack(all_down_bf16)  # (E, d_model, inter)
        n_experts_cached = all_up.shape[0]
        inter_size = all_up.shape[1]
        d_model = all_up.shape[2]
        d_model_down = all_down.shape[1]
        inter_down = all_down.shape[2]

        if fp4:
            # Batched FP4 quantization: reshape (E, rows, cols) → (E*rows, cols),
            # quantize once, reshape back. 4 kernel launches instead of 4*E.
            up_flat = all_up.reshape(-1, d_model)
            packed_flat, sc_flat = deep_gemm.per_token_cast_to_fp4(
                up_flat, use_ue8m0=ue8m0, gran_k=gran_k
            )
            stacked_up = packed_flat.reshape(n_experts_cached, inter_size, -1)
            stacked_up_sc = sc_flat.reshape(n_experts_cached, inter_size, -1)

            down_flat = all_down.reshape(-1, inter_down)
            packed_flat, sc_flat = deep_gemm.per_token_cast_to_fp4(
                down_flat, use_ue8m0=ue8m0, gran_k=gran_k
            )
            stacked_down = packed_flat.reshape(n_experts_cached, d_model_down, -1)
            stacked_down_sc = sc_flat.reshape(n_experts_cached, d_model_down, -1)

            # Transposed: (E, cols, rows) — one contiguous() for all experts
            up_t = all_up.transpose(1, 2).contiguous().reshape(-1, inter_size)
            packed_flat, sc_flat = deep_gemm.per_token_cast_to_fp4(
                up_t, use_ue8m0=ue8m0, gran_k=gran_k
            )
            stacked_up_t = packed_flat.reshape(n_experts_cached, d_model, -1)
            stacked_up_t_sc = sc_flat.reshape(n_experts_cached, d_model, -1)

            down_t = all_down.transpose(1, 2).contiguous().reshape(-1, d_model_down)
            packed_flat, sc_flat = deep_gemm.per_token_cast_to_fp4(
                down_t, use_ue8m0=ue8m0, gran_k=gran_k
            )
            stacked_down_t = packed_flat.reshape(n_experts_cached, inter_down, -1)
            stacked_down_t_sc = sc_flat.reshape(n_experts_cached, inter_down, -1)
        else:
            # FP8: per-block scaling — still per-expert (block scaling dims differ)
            for global_idx_i in range(n_experts_cached):
                w_up = all_up[global_idx_i]
                w_down = all_down[global_idx_i]
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up, use_ue8m0=ue8m0)
                up_list.append(fp8_w)
                up_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_down, use_ue8m0=ue8m0)
                down_list.append(fp8_w)
                down_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up.t().contiguous(), use_ue8m0=ue8m0)
                up_t_list.append(fp8_w)
                up_t_sc.append(sc)
                fp8_w, sc = deep_gemm.per_block_cast_to_fp8(
                    w_down.t().contiguous(), use_ue8m0=ue8m0
                )
                down_t_list.append(fp8_w)
                down_t_sc.append(sc)

            stacked_up = torch.stack(up_list)
            stacked_up_sc = torch.stack(up_sc)
            stacked_down = torch.stack(down_list)
            stacked_down_sc = torch.stack(down_sc)
            stacked_up_t = torch.stack(up_t_list)
            stacked_up_t_sc = torch.stack(up_t_sc)
            stacked_down_t = torch.stack(down_t_list)
            stacked_down_t_sc = torch.stack(down_t_sc)

        if fp4:
            (
                stacked_up,
                stacked_up_sc,
                stacked_down,
                stacked_down_sc,
                stacked_up_t,
                stacked_up_t_sc,
                stacked_down_t,
                stacked_down_t_sc,
            ) = self._pretransform_fp4_scale_set(
                (
                    stacked_up,
                    stacked_up_sc,
                    stacked_down,
                    stacked_down_sc,
                    stacked_up_t,
                    stacked_up_t_sc,
                    stacked_down_t,
                    stacked_down_t_sc,
                )
            )

        g2l = {g: layer_idx for layer_idx, g in enumerate(cached_global_ids)}
        device = stacked_up.device
        g2l_tensor = torch.full((n_routed_experts,), -1, dtype=torch.long, device=device)
        for g, layer_idx in g2l.items():
            g2l_tensor[g] = layer_idx

        if target is not None:
            # Populate the target buffer set (used for double-buffered rebuild)
            target.up = stacked_up
            target.up_sc = stacked_up_sc
            target.down = stacked_down
            target.down_sc = stacked_down_sc
            target.up_t = stacked_up_t
            target.up_t_sc = stacked_up_t_sc
            target.down_t = stacked_down_t
            target.down_t_sc = stacked_down_t_sc
            target.g2l = g2l
            target.g2l_tensor = g2l_tensor
            target.use_fp4 = fp4
            target.fp4_gran_k = gran_k
        else:
            # Populate active buffer and publish to public attributes
            buf = self._active_buf
            buf.up = stacked_up
            buf.up_sc = stacked_up_sc
            buf.down = stacked_down
            buf.down_sc = stacked_down_sc
            buf.up_t = stacked_up_t
            buf.up_t_sc = stacked_up_t_sc
            buf.down_t = stacked_down_t
            buf.down_t_sc = stacked_down_t_sc
            buf.g2l = g2l
            buf.g2l_tensor = g2l_tensor
            buf.use_fp4 = fp4
            buf.fp4_gran_k = gran_k
            self._publish_active()
            self.valid = True

    def rebuild_async(
        self,
        experts: nn.ModuleList,
        n_routed_experts: int,
        owned_mask: list[bool] | None = None,
    ):
        """Kick off FP4/FP8 cache rebuild into the pending (back) buffer.

        Does NOT invalidate the active buffer — forward continues using
        current weights while rebuild runs on a background CUDA stream.
        Call swap_if_ready() before forward to non-blockingly swap in
        the rebuilt buffer when complete.
        """
        if os.environ.get("MESH_DEEPGEMM_DOUBLE_BUFFER_CACHE", "0") != "1":
            self.release()
            return

        device = None
        for i in range(n_routed_experts):
            if experts[i] is not None:
                p = next(experts[i].parameters(), None)
                if p is None:
                    p = next(experts[i].buffers(), None)
                if p is not None:
                    device = p.device
                    break
        if device is None or device.type != "cuda":
            # CPU or no experts — fall back to synchronous into active buffer
            self.update(experts, n_routed_experts, owned_mask)
            return

        if self._rebuild_stream is None:
            self._rebuild_stream = torch.cuda.Stream(device=device)
            self._rebuild_event = torch.cuda.Event()

        # Wait for any prior H2D/broadcast to finish on default stream
        self._rebuild_stream.wait_stream(torch.cuda.current_stream(device))

        with torch.cuda.stream(self._rebuild_stream):
            self.update(experts, n_routed_experts, owned_mask, target=self._pending_buf)

        self._rebuild_event.record(self._rebuild_stream)
        self._rebuilding = True

    def swap_if_ready(self, *, release_pending: bool = False):
        """Non-blocking: swap to rebuilt buffer if rebuild is complete.

        Called before forward. If rebuild hasn't finished, forward uses the
        current active buffer (stale-by-one-update — acceptable staleness).
        """
        if not self._rebuilding:
            return
        if self._rebuild_event is None or not self._rebuild_event.query():
            return  # Still rebuilding — forward uses current active buffer

        # Swap: pending becomes active
        self._active_buf, self._pending_buf = self._pending_buf, self._active_buf
        if release_pending:
            self._pending_buf = _BufferSet()
        self._publish_active()
        self._rebuilding = False
        self.valid = True

    def _publish_active(self):
        """Copy active buffer's tensors to public attributes."""
        buf = self._active_buf
        self.up_fp8 = buf.up
        self.up_scales = buf.up_sc
        self.down_fp8 = buf.down
        self.down_scales = buf.down_sc
        self.up_t_fp8 = buf.up_t
        self.up_t_scales = buf.up_t_sc
        self.down_t_fp8 = buf.down_t
        self.down_t_scales = buf.down_t_sc
        self.global_to_local = buf.g2l
        self._g2l_tensor = buf.g2l_tensor
        self.use_fp4 = buf.use_fp4
        self.fp4_gran_k = buf.fp4_gran_k

    def wait_ready(self, *, release_pending: bool = False):
        """Block default stream until async rebuild completes (if any).

        Used for checkpointing/shutdown where consistency is required.
        Normal training uses swap_if_ready() instead.
        """
        if self._rebuilding and self._rebuild_event is not None:
            device = self.up_fp8.device if self.up_fp8 is not None else torch.cuda.current_device()
            torch.cuda.current_stream(device).wait_event(self._rebuild_event)
            # Swap in the rebuilt buffer
            self._active_buf, self._pending_buf = self._pending_buf, self._active_buf
            if release_pending:
                self._pending_buf = _BufferSet()
            self._publish_active()
            self._rebuilding = False
            self.valid = True

    def discard_pending(self, *, release_pending: bool = True):
        """Drop an in-flight/pending rebuild while keeping the active cache valid."""
        self._rebuilding = False
        if release_pending:
            self._pending_buf = _BufferSet()

    def invalidate(self):
        """Mark cache as stale. Keeps tensors allocated for reuse on rebuild."""
        self.valid = False
        self._rebuilding = False

    def release(self):
        """Release all GPU memory held by cached FP8 tensors."""
        self._active_buf = _BufferSet()
        self._pending_buf = _BufferSet()
        self.up_fp8 = None
        self.up_scales = None
        self.down_fp8 = None
        self.down_scales = None
        self.up_t_fp8 = None
        self.up_t_scales = None
        self.down_t_fp8 = None
        self.down_t_scales = None
        self.global_to_local = {}
        self._g2l_tensor = None
        self.valid = False
        self._rebuilding = False


def _build_grouped_layout(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    n_routed_experts: int,
):
    """Sort tokens by expert and build 128-aligned contiguous layout.

    Returns all bookkeeping tensors needed by forward and backward,
    including per-expert offsets and real token counts for weight gradients.
    """
    n_tokens, d_model = expert_input.shape
    device = expert_input.device

    # Expand top-k assignments: each token appears once per assigned expert
    flat_indices = indices.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_ids = (
        torch.arange(n_tokens, device=device).unsqueeze(1).expand_as(indices).reshape(-1)
    )

    # Sort by expert index for contiguous grouped GEMM
    sort_order = flat_indices.argsort(stable=False)
    sorted_expert_ids = flat_indices[sort_order]
    sorted_token_ids = flat_token_ids[sort_order]
    sorted_weights = flat_weights[sort_order]

    # Count tokens per expert and compute 128-aligned segments
    m_align = deep_gemm.get_m_alignment_for_contiguous_layout()
    expert_counts = torch.bincount(sorted_expert_ids.int(), minlength=n_routed_experts).to(
        torch.int32
    )

    expert_counts_cpu = expert_counts.tolist()
    aligned_ms = []
    for c in expert_counts_cpu:
        aligned_ms.append(deep_gemm.align(max(c, 1), m_align) if c > 0 else 0)
    total_m = sum(aligned_ms)

    if total_m == 0:
        return None  # Caller handles the zero case

    # Build grouped_layout: per-row expert assignment, -1 for padding
    grouped_layout = torch.full((total_m,), -1, dtype=torch.int32, device=device)
    sorted_input = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
    sorted_weights_aligned = torch.empty(total_m, dtype=sorted_weights.dtype, device=device)
    sorted_token_ids_aligned = torch.empty(total_m, dtype=torch.long, device=device)
    # Track original flat index for routing weight gradient
    orig_flat_idx_aligned = torch.empty(total_m, dtype=torch.long, device=device)

    # Per-expert offsets and real counts (for weight gradient computation)
    expert_offsets = torch.zeros(n_routed_experts, dtype=torch.int64, device=device)
    expert_real_counts = torch.zeros(n_routed_experts, dtype=torch.int64, device=device)
    expert_offsets_cpu = [0] * n_routed_experts

    offset = 0
    src_offset = 0
    for g in range(n_routed_experts):
        count = expert_counts_cpu[g]
        aligned = aligned_ms[g]
        expert_offsets_cpu[g] = offset
        expert_offsets[g] = offset
        expert_real_counts[g] = count
        if count == 0:
            continue

        grouped_layout[offset : offset + count] = g
        sorted_input[offset : offset + count] = expert_input[
            sorted_token_ids[src_offset : src_offset + count]
        ].bfloat16()
        sorted_weights_aligned[offset : offset + count] = sorted_weights[
            src_offset : src_offset + count
        ]
        sorted_token_ids_aligned[offset : offset + count] = sorted_token_ids[
            src_offset : src_offset + count
        ]
        orig_flat_idx_aligned[offset : offset + count] = sort_order[src_offset : src_offset + count]

        offset += aligned
        src_offset += count

    return (
        sorted_input,
        grouped_layout,
        sorted_weights_aligned,
        sorted_token_ids_aligned,
        orig_flat_idx_aligned,
        total_m,
        expert_offsets,
        expert_real_counts,
        tuple(expert_offsets_cpu),
        tuple(expert_counts_cpu),
    )


def _build_owned_grouped_layout_sorted(
    expert_input: torch.Tensor,
    sorted_local_eids: torch.Tensor,
    sorted_tids: torch.Tensor,
    sorted_wts: torch.Tensor,
    n_local_experts: int,
):
    """Build DeepGEMM grouped layout for already-sorted owned assignments.

    The owned-expert path receives one row per routed assignment and sorts once
    by local expert ID before entering autograd. The generic layout builder
    would sort again and allocate a virtual assignment input. This version
    keeps the sorted assignment stream as the source of truth and only inserts
    DeepGEMM's required 128-row padding between expert groups.
    """
    n_assignments = int(sorted_local_eids.numel())
    if n_assignments == 0:
        return None

    device = expert_input.device
    d_model = expert_input.shape[1]

    m_align = deep_gemm.get_m_alignment_for_contiguous_layout()
    expert_counts = torch.bincount(sorted_local_eids.int(), minlength=n_local_experts).to(
        torch.int32
    )
    expert_counts_cpu = expert_counts.tolist()
    aligned_ms = [deep_gemm.align(max(c, 1), m_align) if c > 0 else 0 for c in expert_counts_cpu]
    total_m = sum(aligned_ms)
    if total_m == 0:
        return None

    if os.getenv("MESH_DEEPGEMM_SM120_FUSED_LAYOUT", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        try:
            from mesh.participant.backends.spark_native.graph.triton_fp8 import build_grouped_layout_gather_fp8

            fused = build_grouped_layout_gather_fp8(
                expert_input,
                sorted_local_eids,
                sorted_tids,
                sorted_wts,
                n_experts=n_local_experts,
                m_align=m_align,
                use_ue8m0=_use_ue8m0(),
                gran_k=_FP4_GRAN_K,
                tma_packed_scales=_use_tma_packed_activation_scales(),
            )
            if fused is not None:
                (
                    sorted_input,
                    grouped_layout,
                    sorted_weights_aligned,
                    sorted_token_ids_aligned,
                    fused_total_m,
                    expert_offsets,
                    expert_real_counts,
                    pre_fp8_input,
                    pre_input_scales,
                ) = fused
                # Fallback dW still uses CPU tuples. When Triton dW is enabled,
                # avoid synchronizing these tensors just to run the forward path.
                if os.getenv("MESH_DEEPGEMM_TRITON_DW", "0").lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                ):
                    expert_offsets_cpu = ()
                    expert_counts_cpu = ()
                else:
                    expert_offsets_cpu = tuple(int(x) for x in expert_offsets.tolist())
                    expert_counts_cpu = tuple(int(x) for x in expert_real_counts.tolist())
                return (
                    sorted_input,
                    grouped_layout,
                    sorted_weights_aligned,
                    sorted_token_ids_aligned,
                    fused_total_m,
                    expert_offsets,
                    expert_real_counts,
                    expert_offsets_cpu,
                    expert_counts_cpu,
                    pre_fp8_input,
                    pre_input_scales,
                )
        except Exception:
            pass

    grouped_layout = torch.full((total_m,), -1, dtype=torch.int32, device=device)
    sorted_input = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
    sorted_weights_aligned = torch.empty(total_m, dtype=sorted_wts.dtype, device=device)
    sorted_token_ids_aligned = torch.empty(total_m, dtype=torch.long, device=device)
    expert_offsets = torch.zeros(n_local_experts, dtype=torch.int64, device=device)
    expert_real_counts = torch.zeros(n_local_experts, dtype=torch.int64, device=device)
    expert_offsets_cpu = [0] * n_local_experts

    dst_offset = 0
    src_offset = 0
    for local_expert in range(n_local_experts):
        count = expert_counts_cpu[local_expert]
        aligned = aligned_ms[local_expert]
        expert_offsets_cpu[local_expert] = dst_offset
        expert_offsets[local_expert] = dst_offset
        expert_real_counts[local_expert] = count
        if count == 0:
            continue

        dst = slice(dst_offset, dst_offset + count)
        src = slice(src_offset, src_offset + count)
        grouped_layout[dst] = local_expert
        sorted_weights_aligned[dst] = sorted_wts[src]
        sorted_token_ids_aligned[dst] = sorted_tids[src]

        dst_offset += aligned
        src_offset += count

    pre_fp8_input = None
    pre_input_scales = None
    if os.getenv("MESH_DEEPGEMM_FUSED_GATHER_FP8", "0").lower() in ("1", "true", "yes"):
        try:
            from mesh.participant.backends.spark_native.graph.triton_fp8 import gather_bf16_to_fp8

            fused = gather_bf16_to_fp8(
                expert_input,
                sorted_token_ids_aligned,
                grouped_layout,
                use_ue8m0=_use_ue8m0(),
                gran_k=_FP4_GRAN_K,
                tma_packed_scales=_use_tma_packed_activation_scales(),
            )
            if fused is not None:
                sorted_input, pre_fp8_input, pre_input_scales = fused
        except Exception:
            pre_fp8_input = None
            pre_input_scales = None

    if pre_fp8_input is None:
        dst_offset = 0
        src_offset = 0
        for local_expert in range(n_local_experts):
            count = expert_counts_cpu[local_expert]
            aligned = aligned_ms[local_expert]
            if count == 0:
                continue
            dst = slice(dst_offset, dst_offset + count)
            src = slice(src_offset, src_offset + count)
            sorted_input[dst] = expert_input[sorted_tids[src]].bfloat16()
            dst_offset += aligned
            src_offset += count

    return (
        sorted_input,
        grouped_layout,
        sorted_weights_aligned,
        sorted_token_ids_aligned,
        total_m,
        expert_offsets,
        expert_real_counts,
        tuple(expert_offsets_cpu),
        tuple(expert_counts_cpu),
        pre_fp8_input,
        pre_input_scales,
    )


def _run_expert_gemms(
    sorted_input,
    grouped_layout,
    up_fp8,
    up_scales,
    down_fp8,
    down_scales,
    use_fp4=False,
    fp4_gran_k=_FP4_GRAN_K,
    pre_fp8_input=None,
    pre_input_scales=None,
    preserve_up_output: bool = False,
):
    """Run up_proj → relu² → down_proj via grouped GEMM (FP8 or FP8xFP4).

    When use_fp4=True, activations are FP8, weights are FP4 (Blackwell SM10+).
    Shared between forward and backward recomputation.
    Returns (up_output, down_output) both in bf16.
    """
    total_m, d_model = sorted_input.shape
    intermediate_size = up_fp8.shape[1]
    device = sorted_input.device
    ue8m0 = _use_ue8m0()

    # FP8 cast activations (always FP8 regardless of weight format). The
    # owned-expert path can precompute this while gathering routed rows.
    if pre_fp8_input is not None and pre_input_scales is not None:
        fp8_input, input_scales = pre_fp8_input, pre_input_scales
    else:
        fp8_input, input_scales = _cast_activation_to_fp8(
            sorted_input,
            gran_k=fp4_gran_k,
        )

    # Up projection: NT (activations @ weights^T)
    up_output = torch.empty(total_m, intermediate_size, dtype=torch.bfloat16, device=device)
    if use_fp4:
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (fp8_input, input_scales),
            (up_fp8, up_scales),
            up_output,
            grouped_layout,
            recipe_a=(1, fp4_gran_k),
            recipe_b=(1, fp4_gran_k),
        )
    else:
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (fp8_input, input_scales),
            (up_fp8, up_scales),
            up_output,
            grouped_layout,
        )

    fused_relu2_fp8 = None
    if os.getenv("MESH_DEEPGEMM_FUSED_RELU2_FP8", "0").lower() in ("1", "true", "yes"):
        try:
            from mesh.participant.backends.spark_native.graph.triton_fp8 import relu2_to_fp8

            fused_relu2_fp8 = relu2_to_fp8(
                up_output,
                use_ue8m0=ue8m0,
                gran_k=fp4_gran_k,
                tma_packed_scales=_use_tma_packed_activation_scales(),
            )
        except Exception:
            fused_relu2_fp8 = None

    if fused_relu2_fp8 is None:
        # Avoid materializing a second bf16 intermediate. At 8k context with
        # high top-k this buffer is multi-GB and was the observed C=12/105B OOM.
        # Backward recompute needs the pre-activation for relu² derivatives, so
        # preserve_up_output keeps the older allocation-heavy behavior there.
        hidden = torch.relu(up_output) if preserve_up_output else up_output.clamp_min_(0)
        hidden.mul_(hidden)
        fp8_hidden, hidden_scales = _cast_activation_to_fp8(
            hidden,
            gran_k=fp4_gran_k,
        )
    else:
        fp8_hidden, hidden_scales = fused_relu2_fp8

    # Down projection: NT
    down_output = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
    if use_fp4:
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (fp8_hidden, hidden_scales),
            (down_fp8, down_scales),
            down_output,
            grouped_layout,
            recipe_a=(1, fp4_gran_k),
            recipe_b=(1, fp4_gran_k),
        )
    else:
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (fp8_hidden, hidden_scales),
            (down_fp8, down_scales),
            down_output,
            grouped_layout,
        )

    return up_output, down_output


def _run_sm120_fused_relu2_scatter(
    *,
    fp8_input: torch.Tensor,
    input_scales: torch.Tensor,
    grouped_layout: torch.Tensor,
    route_weights: torch.Tensor,
    row_ids: torch.Tensor,
    up_fp4: torch.Tensor,
    up_scales: torch.Tensor,
    down_fp4: torch.Tensor,
    down_scales: torch.Tensor,
    n_tokens: int,
    d_model: int,
    fp4_gran_k: int,
) -> torch.Tensor:
    """Native SM120 FP8xFP4 ReLU2 MLP with fused activation and scatter.

    Route weights are applied in the ReLU2 epilogue before the linear down
    projection. This is algebraically identical to weighting after the down
    projection, while allowing both BF16 expert intermediates to disappear.
    """
    total_m = int(grouped_layout.numel())
    intermediate = int(up_fp4.shape[1])
    activation_gran = 128
    hidden_fp8 = torch.empty(
        total_m,
        intermediate,
        dtype=torch.float8_e4m3fn,
        device=fp8_input.device,
    )
    hidden_scales = torch.empty(
        total_m,
        (intermediate + activation_gran - 1) // activation_gran,
        dtype=torch.float32,
        device=fp8_input.device,
    )
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous_relu2_fp8(
        (fp8_input, input_scales),
        (up_fp4, up_scales),
        hidden_fp8,
        hidden_scales,
        route_weights.float(),
        grouped_layout,
        recipe_a=(1, fp4_gran_k),
        recipe_b=(1, fp4_gran_k),
    )
    output = torch.zeros(
        n_tokens,
        d_model,
        dtype=torch.bfloat16,
        device=fp8_input.device,
    )
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous_scatter_bf16(
        (hidden_fp8, hidden_scales),
        (down_fp4, down_scales),
        output,
        row_ids,
        grouped_layout,
        recipe_a=(1, activation_gran),
        recipe_b=(1, fp4_gran_k),
    )
    return output


class _DeepGEMMMoEFn(torch.autograd.Function):
    """Autograd function for FP8 grouped GEMM MoE dispatch.

    Forward: FP8 up_proj (NT) → relu² → FP8 down_proj (NT) → weighted scatter.
    Backward: recompute forward GEMMs, then compute gradients via NT with transposed weights.

    Memory-efficient: only saves sorted_input + bookkeeping (~135MB/layer).
    up_output and down_output are recomputed in backward (2 extra GEMMs).
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,  # (n_tokens, d_model), requires_grad
        weights,  # (n_tokens, top_k), requires_grad (router weights)
        indices,  # (n_tokens, top_k), no grad (discrete)
        up_fp8,
        up_scales,
        down_fp8,
        down_scales,
        up_t_fp8,
        up_t_scales,
        down_t_fp8,
        down_t_scales,
        n_routed_experts,
        use_fp4,  # bool: True if weights are FP4 packed
        fp4_gran_k,  # int: FP4 scale granularity
    ):
        n_tokens, d_model = expert_input.shape
        device = expert_input.device

        layout = _build_grouped_layout(expert_input, indices, weights, n_routed_experts)
        if layout is None:
            ctx._zero = True
            ctx._n_tokens = n_tokens
            ctx._d_model = d_model
            ctx._indices_shape = indices.shape
            ctx._input_dtype = expert_input.dtype
            ctx._weights_dtype = weights.dtype
            return torch.zeros(n_tokens, d_model, dtype=expert_input.dtype, device=device)

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
            total_m,
            _expert_offsets,
            _expert_real_counts,
            _expert_offsets_cpu,
            _expert_counts_cpu,
        ) = layout
        ctx._zero = False

        # Run forward GEMMs
        up_output, down_output = _run_expert_gemms(
            sorted_input,
            grouped_layout,
            up_fp8,
            up_scales,
            down_fp8,
            down_scales,
            use_fp4=use_fp4,
            fp4_gran_k=fp4_gran_k,
        )

        # Scatter: weighted accumulation
        real_mask = grouped_layout >= 0
        real_output = down_output[real_mask]
        real_weights = sorted_weights_aligned[real_mask]
        real_token_ids = sorted_token_ids_aligned[real_mask]

        output = torch.zeros(n_tokens, d_model, dtype=torch.bfloat16, device=device)
        output.index_add_(
            0,
            real_token_ids,
            real_output * real_weights.to(real_output.dtype).unsqueeze(1),
        )

        # Save minimal tensors for backward (memory-efficient: recompute GEMMs)
        ctx.save_for_backward(
            sorted_input,  # (total_m, d_model) — recompute up/down from this
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
        )
        # Weight caches (forward for recompute, backward-transposed for gradients)
        ctx._up_fp8 = up_fp8
        ctx._up_scales = up_scales
        ctx._down_fp8 = down_fp8
        ctx._down_scales = down_scales
        ctx._up_t_fp8 = up_t_fp8
        ctx._up_t_scales = up_t_scales
        ctx._down_t_fp8 = down_t_fp8
        ctx._down_t_scales = down_t_scales
        ctx._n_tokens = n_tokens
        ctx._d_model = d_model
        ctx._indices_shape = indices.shape
        ctx._input_dtype = expert_input.dtype
        ctx._weights_dtype = weights.dtype
        ctx._use_fp4 = use_fp4
        ctx._fp4_gran_k = fp4_gran_k

        return output.to(expert_input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx._zero:
            n_tokens = ctx._n_tokens
            d_model = ctx._d_model
            return (
                torch.zeros(n_tokens, d_model, dtype=ctx._input_dtype, device=grad_output.device),
                torch.zeros(
                    ctx._indices_shape,
                    dtype=ctx._weights_dtype,
                    device=grad_output.device,
                ),
                *([None] * 12),  # indices + 8 cache + n_routed + use_fp4 + fp4_gran_k
            )

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
        ) = ctx.saved_tensors

        total_m = grouped_layout.shape[0]
        d_model = ctx._d_model
        n_tokens = ctx._n_tokens
        device = grad_output.device
        use_fp4 = ctx._use_fp4
        fp4_gran_k = ctx._fp4_gran_k

        real_mask = grouped_layout >= 0
        real_token_ids = sorted_token_ids_aligned[real_mask]
        real_weights = sorted_weights_aligned[real_mask]

        # Recompute forward GEMMs (memory-efficient: 2 extra GEMMs instead of saving ~470MB/layer)
        up_output, down_output = _run_expert_gemms(
            sorted_input,
            grouped_layout,
            ctx._up_fp8,
            ctx._up_scales,
            ctx._down_fp8,
            ctx._down_scales,
            use_fp4=use_fp4,
            fp4_gran_k=fp4_gran_k,
            preserve_up_output=True,
        )
        intermediate_size = up_output.shape[1]

        # 1. Gather grad_output into grouped layout (reverse of scatter)
        grad_down = torch.zeros(total_m, d_model, dtype=torch.bfloat16, device=device)
        grad_down[real_mask] = grad_output[real_token_ids].bfloat16() * real_weights.to(
            torch.bfloat16
        ).unsqueeze(1)

        # 2. Backward through down_proj: grad_h = grad_down @ W_down
        #    = grad_down @ (W_down^T)^T  →  NT with B = W_down^T = down_t
        fp8_grad_down, gd_scales = _cast_activation_to_fp8(
            grad_down,
            gran_k=fp4_gran_k,
        )
        grad_h_act = torch.empty(total_m, intermediate_size, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
            )

        # 3. relu² backward: d/dh relu²(h) = 2 * relu(h)
        up_output.clamp_min_(0)
        grad_h = grad_h_act.mul_(up_output).mul_(2.0)
        del up_output

        # 4. Backward through up_proj: grad_input = grad_h @ W_up
        fp8_grad_h, gh_scales = _cast_activation_to_fp8(
            grad_h,
            gran_k=fp4_gran_k,
        )
        grad_input_grouped = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
            )

        # 5. Scatter grad_input back to original token order
        grad_expert_input = torch.zeros(n_tokens, d_model, dtype=ctx._input_dtype, device=device)
        grad_expert_input.index_add_(
            0,
            real_token_ids,
            grad_input_grouped[real_mask].to(ctx._input_dtype),
        )

        # 6. Routing weight gradient
        real_down = down_output[real_mask]
        del down_output
        real_grad_out = grad_output[real_token_ids]
        grad_weight_real = (real_grad_out * real_down.to(real_grad_out.dtype)).sum(dim=-1)

        real_orig_idx = orig_flat_idx_aligned[real_mask]
        n_flat = ctx._indices_shape[0] * ctx._indices_shape[1]
        grad_flat_weights = torch.zeros(n_flat, dtype=grad_output.dtype, device=device)
        grad_flat_weights.index_add_(0, real_orig_idx, grad_weight_real)
        grad_weights = grad_flat_weights.reshape(ctx._indices_shape).to(ctx._weights_dtype)

        # Return grads for: expert_input, weights, indices, 8 cache tensors,
        # n_routed_experts, use_fp4, fp4_gran_k
        return (
            grad_expert_input,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def deepgemm_moe_forward(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    experts: nn.ModuleList,
    n_routed_experts: int,
    cache: DeepGEMMExpertCache | None = None,
) -> torch.Tensor:
    """Differentiable FP8 grouped GEMM forward for all routed experts.

    Uses torch.autograd.Function for correct gradient propagation through
    both expert_input (for latent projections, norms) and routing weights
    (for router training).

    Args:
        expert_input: (n_tokens, d_model) — post-norm, post-latent-proj tokens
        indices: (n_tokens, top_k) — expert assignments per token
        weights: (n_tokens, top_k) — routing weights per token
        experts: nn.ModuleList of ExpertMLP
        n_routed_experts: total number of routed experts
        cache: optional FP8 weight cache (avoids re-quantizing every step)

    Returns:
        (n_tokens, d_model) — weighted sum of expert outputs
    """
    # Ensure cache is valid
    if cache is not None and not cache.valid:
        cache.update(experts)
    if cache is None:
        cache = DeepGEMMExpertCache()
        cache.update(experts)

    return _DeepGEMMMoEFn.apply(
        expert_input,
        weights,
        indices,
        cache.up_fp8,
        cache.up_scales,
        cache.down_fp8,
        cache.down_scales,
        cache.up_t_fp8,
        cache.up_t_scales,
        cache.down_t_fp8,
        cache.down_t_scales,
        n_routed_experts,
        cache.use_fp4,
        cache.fp4_gran_k,
    )


# ── Trainable expert path (with weight gradients) ───────────────────────


def _vectorized_ternary_ste(weights: torch.Tensor) -> torch.Tensor:
    """Apply ternary STE quantization to stacked weights.

    Args:
        weights: (E, out_features, in_features) master weights.

    Returns:
        STE-quantized weights: same shape, gradients pass through via STE.
    """
    alpha = weights.abs().mean(dim=(-1, -2), keepdim=True).clamp(min=1e-5)
    w_scaled = weights / alpha
    w_quant = w_scaled.round().clamp(-1, 1) * alpha
    return weights + (w_quant - weights).detach()


def _build_fp8_cache_from_stacked(all_up: torch.Tensor, all_down: torch.Tensor):
    """Build FP8/FP4 forward + transposed caches from stacked weight tensors.

    Uses FP4 on Blackwell (SM10+), FP8 on Hopper (SM9).
    Batched quantization: 4 kernel launches (FP4) instead of 4*E.

    Args:
        all_up: (E, intermediate, d_model) — dequantized/STE weights.
        all_down: (E, d_model, intermediate) — dequantized/STE weights.

    Returns:
        Tuple of (up, up_sc, down, down_sc, up_t, up_t_sc, down_t, down_t_sc, use_fp4, fp4_gran_k).
    """
    ue8m0 = _use_ue8m0()
    fp4 = _use_fp4()
    gran_k = _FP4_GRAN_K
    n_experts = all_up.shape[0]
    inter_size = all_up.shape[1]
    d_model = all_up.shape[2]
    d_model_down = all_down.shape[1]
    inter_down = all_down.shape[2]

    all_up_bf16 = all_up.bfloat16()
    all_down_bf16 = all_down.bfloat16()

    if fp4:
        # Batched FP4: reshape (E, rows, cols) → (E*rows, cols), quantize, reshape back
        up_flat = all_up_bf16.reshape(-1, d_model)
        packed, sc = deep_gemm.per_token_cast_to_fp4(up_flat, use_ue8m0=ue8m0, gran_k=gran_k)
        stk_up = packed.reshape(n_experts, inter_size, -1)
        stk_up_sc = sc.reshape(n_experts, inter_size, -1)

        down_flat = all_down_bf16.reshape(-1, inter_down)
        packed, sc = deep_gemm.per_token_cast_to_fp4(down_flat, use_ue8m0=ue8m0, gran_k=gran_k)
        stk_down = packed.reshape(n_experts, d_model_down, -1)
        stk_down_sc = sc.reshape(n_experts, d_model_down, -1)

        up_t = all_up_bf16.transpose(1, 2).contiguous().reshape(-1, inter_size)
        packed, sc = deep_gemm.per_token_cast_to_fp4(up_t, use_ue8m0=ue8m0, gran_k=gran_k)
        stk_up_t = packed.reshape(n_experts, d_model, -1)
        stk_up_t_sc = sc.reshape(n_experts, d_model, -1)

        down_t = all_down_bf16.transpose(1, 2).contiguous().reshape(-1, d_model_down)
        packed, sc = deep_gemm.per_token_cast_to_fp4(down_t, use_ue8m0=ue8m0, gran_k=gran_k)
        stk_down_t = packed.reshape(n_experts, inter_down, -1)
        stk_down_t_sc = sc.reshape(n_experts, inter_down, -1)

        return (
            stk_up,
            stk_up_sc,
            stk_down,
            stk_down_sc,
            stk_up_t,
            stk_up_t_sc,
            stk_down_t,
            stk_down_t_sc,
            fp4,
            gran_k,
        )
    else:
        # FP8: per-block scaling — still per-expert
        up_list, up_sc = [], []
        down_list, down_sc = [], []
        up_t_list, up_t_sc = [], []
        down_t_list, down_t_sc = [], []

        for g in range(n_experts):
            w_up = all_up_bf16[g]
            w_down = all_down_bf16[g]
            fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up, use_ue8m0=ue8m0)
            up_list.append(fp8_w)
            up_sc.append(sc)
            fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_down, use_ue8m0=ue8m0)
            down_list.append(fp8_w)
            down_sc.append(sc)
            fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_up.t().contiguous(), use_ue8m0=ue8m0)
            up_t_list.append(fp8_w)
            up_t_sc.append(sc)
            fp8_w, sc = deep_gemm.per_block_cast_to_fp8(w_down.t().contiguous(), use_ue8m0=ue8m0)
            down_t_list.append(fp8_w)
            down_t_sc.append(sc)

        return (
            torch.stack(up_list),
            torch.stack(up_sc),
            torch.stack(down_list),
            torch.stack(down_sc),
            torch.stack(up_t_list),
            torch.stack(up_t_sc),
            torch.stack(down_t_list),
            torch.stack(down_t_sc),
            fp4,
            gran_k,
        )


class _DeepGEMMMoETrainFn(torch.autograd.Function):
    """Autograd function for FP8 grouped GEMM MoE with expert weight gradients.

    Like _DeepGEMMMoEFn but also computes dW for expert up_proj and down_proj.
    Forward uses FP8 grouped GEMM for speed; weight gradients are computed
    in bf16 for accuracy. STE is handled outside this function.
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,  # (n_tokens, d_model), requires_grad
        weights,  # (n_tokens, top_k), requires_grad (router weights)
        indices,  # (n_tokens, top_k), no grad (discrete)
        all_up_w,  # (E, intermediate, d_model), requires_grad
        all_down_w,  # (E, d_model, intermediate), requires_grad
        n_routed_experts,
    ):
        n_tokens, d_model = expert_input.shape
        device = expert_input.device
        intermediate_size = all_up_w.shape[1]

        # Build FP8/FP4 caches from stacked weights (non-differentiable quantization)
        (
            up_fp8,
            up_scales,
            down_fp8,
            down_scales,
            up_t_fp8,
            up_t_scales,
            down_t_fp8,
            down_t_scales,
            _use_fp4_flag,
            _fp4_gran_k,
        ) = _build_fp8_cache_from_stacked(all_up_w.detach(), all_down_w.detach())

        # Build grouped layout
        layout = _build_grouped_layout(expert_input, indices, weights, n_routed_experts)
        if layout is None:
            ctx._zero = True
            ctx._n_tokens = n_tokens
            ctx._d_model = d_model
            ctx._indices_shape = indices.shape
            ctx._input_dtype = expert_input.dtype
            ctx._weights_dtype = weights.dtype
            ctx._n_experts = n_routed_experts
            ctx._intermediate_size = intermediate_size
            return torch.zeros(n_tokens, d_model, dtype=expert_input.dtype, device=device)

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
            total_m,
            expert_offsets,
            expert_real_counts,
            expert_offsets_cpu,
            expert_counts_cpu,
        ) = layout
        ctx._zero = False

        # Run forward GEMMs (FP8 or FP8xFP4 grouped)
        up_output, down_output = _run_expert_gemms(
            sorted_input,
            grouped_layout,
            up_fp8,
            up_scales,
            down_fp8,
            down_scales,
            use_fp4=_use_fp4_flag,
            fp4_gran_k=_fp4_gran_k,
        )

        # Scatter: weighted accumulation
        real_mask = grouped_layout >= 0
        real_output = down_output[real_mask]
        real_weights = sorted_weights_aligned[real_mask]
        real_token_ids = sorted_token_ids_aligned[real_mask]

        output = torch.zeros(n_tokens, d_model, dtype=torch.bfloat16, device=device)
        output.index_add_(
            0,
            real_token_ids,
            real_output * real_weights.to(real_output.dtype).unsqueeze(1),
        )

        # Save for backward
        ctx.save_for_backward(
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
            expert_offsets,
            expert_real_counts,
        )
        ctx._up_fp8 = up_fp8
        ctx._up_scales = up_scales
        ctx._down_fp8 = down_fp8
        ctx._down_scales = down_scales
        ctx._up_t_fp8 = up_t_fp8
        ctx._up_t_scales = up_t_scales
        ctx._down_t_fp8 = down_t_fp8
        ctx._down_t_scales = down_t_scales
        ctx._use_fp4 = _use_fp4_flag
        ctx._fp4_gran_k = _fp4_gran_k
        ctx._n_tokens = n_tokens
        ctx._d_model = d_model
        ctx._indices_shape = indices.shape
        ctx._input_dtype = expert_input.dtype
        ctx._weights_dtype = weights.dtype
        ctx._expert_w_dtype = all_up_w.dtype  # For weight gradient dtype
        ctx._n_experts = n_routed_experts
        ctx._intermediate_size = intermediate_size
        ctx._expert_offsets_cpu = expert_offsets_cpu
        ctx._expert_counts_cpu = expert_counts_cpu

        return output.to(expert_input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx._zero:
            n = ctx._n_tokens
            d = ctx._d_model
            E = ctx._n_experts
            inter = ctx._intermediate_size
            dev = grad_output.device
            wd = ctx._expert_w_dtype
            return (
                torch.zeros(n, d, dtype=ctx._input_dtype, device=dev),
                torch.zeros(ctx._indices_shape, dtype=ctx._weights_dtype, device=dev),
                None,
                torch.zeros(E, inter, d, dtype=wd, device=dev),
                torch.zeros(E, d, inter, dtype=wd, device=dev),
                None,
            )

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            orig_flat_idx_aligned,
            expert_offsets,
            expert_real_counts,
        ) = ctx.saved_tensors

        total_m = grouped_layout.shape[0]
        d_model = ctx._d_model
        n_tokens = ctx._n_tokens
        n_experts = ctx._n_experts
        intermediate_size = ctx._intermediate_size
        device = grad_output.device
        use_fp4 = ctx._use_fp4
        fp4_gran_k = ctx._fp4_gran_k

        real_mask = grouped_layout >= 0
        real_token_ids = sorted_token_ids_aligned[real_mask]
        real_weights = sorted_weights_aligned[real_mask]

        # Recompute forward GEMMs (memory-efficient)
        up_output, down_output = _run_expert_gemms(
            sorted_input,
            grouped_layout,
            ctx._up_fp8,
            ctx._up_scales,
            ctx._down_fp8,
            ctx._down_scales,
            use_fp4=use_fp4,
            fp4_gran_k=fp4_gran_k,
            preserve_up_output=True,
        )

        # 1. Gather grad_output into grouped layout
        grad_down = torch.zeros(total_m, d_model, dtype=torch.bfloat16, device=device)
        grad_down[real_mask] = grad_output[real_token_ids].bfloat16() * real_weights.to(
            torch.bfloat16
        ).unsqueeze(1)

        # 2. Backward through down_proj: grad_h_act = grad_down @ W_down
        fp8_grad_down, gd_scales = _cast_activation_to_fp8(
            grad_down,
            gran_k=fp4_gran_k,
        )
        grad_h_act = torch.empty(total_m, intermediate_size, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
            )

        # 3. relu² backward and reuse the dead up_output buffer for h_activated.
        up_output.clamp_min_(0)
        grad_h = grad_h_act.mul_(up_output).mul_(2.0)
        h_activated = up_output.mul_(up_output)

        # 4. Backward through up_proj: grad_input = grad_h @ W_up
        fp8_grad_h, gh_scales = _cast_activation_to_fp8(
            grad_h,
            gran_k=fp4_gran_k,
        )
        grad_input_grouped = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
            )

        # 5. Scatter grad_input back to original token order
        grad_expert_input = torch.zeros(n_tokens, d_model, dtype=ctx._input_dtype, device=device)
        grad_expert_input.index_add_(
            0,
            real_token_ids,
            grad_input_grouped[real_mask].to(ctx._input_dtype),
        )

        # 6. Routing weight gradient
        real_down = down_output[real_mask]
        del down_output
        real_grad_out = grad_output[real_token_ids]
        grad_weight_real = (real_grad_out * real_down.to(real_grad_out.dtype)).sum(dim=-1)
        real_orig_idx = orig_flat_idx_aligned[real_mask]
        n_flat = ctx._indices_shape[0] * ctx._indices_shape[1]
        grad_flat_weights = torch.zeros(n_flat, dtype=grad_output.dtype, device=device)
        grad_flat_weights.index_add_(0, real_orig_idx, grad_weight_real)
        grad_weights = grad_flat_weights.reshape(ctx._indices_shape).to(ctx._weights_dtype)

        # 7. Expert weight gradients via chunked batched GEMM
        # dW_up[g] = grad_h[g]^T @ sorted_input[g]
        # dW_down[g] = grad_down[g]^T @ h_activated[g]
        # Batched with torch.bmm to avoid 512 individual kernel launches.
        grad_all_up = torch.zeros(
            n_experts, intermediate_size, d_model, dtype=torch.bfloat16, device=device
        )
        grad_all_down = torch.zeros(
            n_experts, d_model, intermediate_size, dtype=torch.bfloat16, device=device
        )

        counts_cpu = ctx._expert_counts_cpu
        offsets_cpu = ctx._expert_offsets_cpu
        CHUNK = 32  # Process 32 experts per bmm call

        for chunk_start in range(0, n_experts, CHUNK):
            chunk_end = min(chunk_start + CHUNK, n_experts)
            chunk_counts = counts_cpu[chunk_start:chunk_end]
            chunk_offsets = offsets_cpu[chunk_start:chunk_end]

            # Skip entirely empty chunks
            if not any(c > 0 for c in chunk_counts):
                continue

            max_t = max(chunk_counts)
            n_chunk = chunk_end - chunk_start

            # Build padded batched tensors (zero-padded rows contribute nothing)
            batch_inp = torch.zeros(n_chunk, max_t, d_model, dtype=torch.bfloat16, device=device)
            batch_gh = torch.zeros(
                n_chunk, max_t, intermediate_size, dtype=torch.bfloat16, device=device
            )
            batch_gd = torch.zeros(n_chunk, max_t, d_model, dtype=torch.bfloat16, device=device)
            batch_ha = torch.zeros(
                n_chunk, max_t, intermediate_size, dtype=torch.bfloat16, device=device
            )

            for local_i in range(n_chunk):
                c = chunk_counts[local_i]
                if c == 0:
                    continue
                off = chunk_offsets[local_i]
                batch_inp[local_i, :c] = sorted_input[off : off + c]
                batch_gh[local_i, :c] = grad_h[off : off + c]
                batch_gd[local_i, :c] = grad_down[off : off + c]
                batch_ha[local_i, :c] = h_activated[off : off + c]

            # dW_up = grad_h^T @ input: (chunk, inter, max_t) @ (chunk, max_t, d) = (chunk, inter, d)
            grad_all_up[chunk_start:chunk_end] = torch.bmm(batch_gh.transpose(1, 2), batch_inp)
            del batch_inp, batch_gh
            # dW_down = grad_down^T @ h_act: (chunk, d, max_t) @ (chunk, max_t, inter) = (chunk, d, inter)
            grad_all_down[chunk_start:chunk_end] = torch.bmm(batch_gd.transpose(1, 2), batch_ha)
            del batch_gd, batch_ha

        # Return grads: expert_input, weights, indices, all_up_w, all_down_w, n_routed_experts
        return (
            grad_expert_input,
            grad_weights,
            None,
            grad_all_up.to(ctx._expert_w_dtype),
            grad_all_down.to(ctx._expert_w_dtype),
            None,
        )


def deepgemm_moe_forward_train(
    expert_input: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    experts: nn.ModuleList,
    n_routed_experts: int,
    ternary: bool = False,
) -> torch.Tensor:
    """Differentiable FP8 grouped GEMM for trainable experts with weight gradients.

    Stacks expert weights, optionally applies ternary STE, builds FP8 cache,
    and runs grouped GEMM. Backward computes gradients for expert weights,
    expert input, and routing weights.

    Args:
        expert_input: (n_tokens, d_model) — post-norm tokens.
        indices: (n_tokens, top_k) — expert assignments.
        weights: (n_tokens, top_k) — routing weights.
        experts: nn.ModuleList of ExpertMLP/TernaryExpertMLP.
        n_routed_experts: total number of routed experts.
        ternary: if True, apply vectorized ternary STE quantization.

    Returns:
        (n_tokens, d_model) — weighted sum of expert outputs.
    """
    # Stack expert weights (differentiable: gradients flow back via torch.stack)
    all_up = torch.stack([e.up_proj.weight for e in experts])
    all_down = torch.stack([e.down_proj.weight for e in experts])

    # Apply ternary STE (gradients pass through unchanged)
    if ternary:
        all_up = _vectorized_ternary_ste(all_up)
        all_down = _vectorized_ternary_ste(all_down)

    return _DeepGEMMMoETrainFn.apply(
        expert_input,
        weights,
        indices,
        all_up,
        all_down,
        n_routed_experts,
    )


# ── Owned-expert FP8 grouped GEMM with staging backward ──────────────


class _DeepGEMMOwnedStagingFn(torch.autograd.Function):
    """FP8 grouped GEMM for owned experts with dW routed to GPU staging buffers.

    Forward: FP8 up_proj (NT) → relu² → FP8 down_proj (NT) → weighted scatter.
    Backward:
      - dx: FP8 grouped GEMM with transposed weights
      - dW: bf16 chunked batched matmul, accumulated into staging tensors
      - d_weights: router weight gradients via dot product

    The staging tensors are the gradient accumulators for the CPU optimizer
    pipeline (ExpertGradientPipeline). Backward add_() runs on d2h_stream
    to overlap with default stream computation.
    """

    @staticmethod
    def forward(
        ctx,
        expert_input,  # (n_tokens, d_model), requires_grad
        sorted_eids,  # (n_assignments,) — local expert IDs
        sorted_tids,  # (n_assignments,) — token indices into expert_input
        sorted_wts,  # (n_assignments,) — routing weights
        cache_up_fp8,
        cache_up_scales,
        cache_down_fp8,
        cache_down_scales,
        cache_up_t_fp8,
        cache_up_t_scales,
        cache_down_t_fp8,
        cache_down_t_scales,
        n_local_experts,  # number of local (owned) experts in cache
        # Staging buffers (may be None if not training)
        staging_up,
        staging_down,
        d2h_stream,
        d2h_event,
        dirty_flag_holder,
        # Global→local expert ID tensor for backward dW routing
        owned_expert_ids_tensor,  # (n_owned,) global expert IDs for staging index
        use_fp4,  # bool: True if weights are FP4 packed
        fp4_gran_k,  # int: FP4 scale granularity
        direct_up_master=None,
        direct_down_master=None,
        direct_expert_lr: float = 0.0,
    ):
        n_tokens, d_model = expert_input.shape
        device = expert_input.device

        layout = _build_owned_grouped_layout_sorted(
            expert_input,
            sorted_eids,
            sorted_tids,
            sorted_wts,
            n_local_experts,
        )

        if layout is None:
            ctx._zero = True
            ctx._n_tokens = n_tokens
            ctx._d_model = d_model
            ctx._input_dtype = expert_input.dtype
            return torch.zeros(n_tokens, d_model, dtype=expert_input.dtype, device=device)

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            total_m,
            expert_offsets,
            expert_real_counts,
            expert_offsets_cpu,
            expert_counts_cpu,
            pre_fp8_input,
            pre_input_scales,
        ) = layout
        ctx._zero = False

        native_fused_forward = (
            use_fp4
            and pre_fp8_input is not None
            and pre_input_scales is not None
            and hasattr(
                deep_gemm,
                "m_grouped_fp8_fp4_gemm_nt_contiguous_relu2_fp8",
            )
            and hasattr(
                deep_gemm,
                "m_grouped_fp8_fp4_gemm_nt_contiguous_scatter_bf16",
            )
            and os.getenv("MESH_DEEPGEMM_SM120_FUSED_RELU2_SCATTER", "0").lower()
            in ("1", "true", "yes", "on")
        )
        if native_fused_forward:
            output = _run_sm120_fused_relu2_scatter(
                fp8_input=pre_fp8_input,
                input_scales=pre_input_scales,
                grouped_layout=grouped_layout,
                route_weights=sorted_weights_aligned,
                row_ids=sorted_token_ids_aligned,
                up_fp4=cache_up_fp8,
                up_scales=cache_up_scales,
                down_fp4=cache_down_fp8,
                down_scales=cache_down_scales,
                n_tokens=n_tokens,
                d_model=d_model,
                fp4_gran_k=fp4_gran_k,
            )
        else:
            # Run forward GEMMs (FP8 or FP8xFP4).
            _up_output, down_output = _run_expert_gemms(
                sorted_input,
                grouped_layout,
                cache_up_fp8,
                cache_up_scales,
                cache_down_fp8,
                cache_down_scales,
                use_fp4=use_fp4,
                fp4_gran_k=fp4_gran_k,
                pre_fp8_input=pre_fp8_input,
                pre_input_scales=pre_input_scales,
            )

            output = torch.zeros(n_tokens, d_model, dtype=torch.bfloat16, device=device)
            routed_with_triton = False
            if os.getenv("MESH_DEEPGEMM_TRITON_ROUTING", "0").lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                try:
                    from mesh.participant.backends.spark_native.graph.triton_moe_routing import weighted_scatter_add

                    routed_with_triton = weighted_scatter_add(
                        down_output,
                        sorted_token_ids_aligned,
                        sorted_weights_aligned,
                        grouped_layout,
                        output,
                    )
                except Exception:
                    routed_with_triton = False
            if not routed_with_triton:
                # Scatter weighted expert outputs directly back to source tokens.
                real_mask = grouped_layout >= 0
                real_output = down_output[real_mask]
                real_token_ids = sorted_token_ids_aligned[real_mask]
                real_weights = sorted_weights_aligned[real_mask]
                output.index_add_(
                    0,
                    real_token_ids,
                    real_output * real_weights.unsqueeze(1).to(torch.bfloat16),
                )

        # Save for backward
        ctx.save_for_backward(
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            expert_offsets,
            expert_real_counts,
            expert_input,
        )
        ctx._up_fp8 = cache_up_fp8
        ctx._up_scales = cache_up_scales
        ctx._down_fp8 = cache_down_fp8
        ctx._down_scales = cache_down_scales
        ctx._up_t_fp8 = cache_up_t_fp8
        ctx._up_t_scales = cache_up_t_scales
        ctx._down_t_fp8 = cache_down_t_fp8
        ctx._down_t_scales = cache_down_t_scales
        ctx._n_tokens = n_tokens
        ctx._d_model = d_model
        ctx._input_dtype = expert_input.dtype
        ctx._n_local_experts = n_local_experts
        ctx._staging_up = staging_up
        ctx._staging_down = staging_down
        ctx._d2h_stream = d2h_stream
        ctx._d2h_event = d2h_event
        ctx._dirty_flag_holder = dirty_flag_holder
        ctx._owned_expert_ids_tensor = owned_expert_ids_tensor
        ctx._use_fp4 = use_fp4
        ctx._fp4_gran_k = fp4_gran_k
        ctx._direct_up_master = direct_up_master
        ctx._direct_down_master = direct_down_master
        ctx._direct_expert_lr = direct_expert_lr
        ctx._expert_offsets_cpu = expert_offsets_cpu
        ctx._expert_counts_cpu = expert_counts_cpu

        return output.to(expert_input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx._zero:
            n = ctx._n_tokens
            d = ctx._d_model
            dev = grad_output.device
            # 24 inputs: expert_input, sorted_eids, sorted_tids, sorted_wts,
            # 8 cache tensors, n_local_experts,
            # staging_up, staging_down, d2h_stream, d2h_event, dirty_flag_holder,
            # owned_expert_ids_tensor, use_fp4, fp4_gran_k,
            # direct_up_master, direct_down_master, direct_expert_lr
            return (
                torch.zeros(n, d, dtype=ctx._input_dtype, device=dev),
                *([None] * 23),
            )

        (
            sorted_input,
            grouped_layout,
            sorted_weights_aligned,
            sorted_token_ids_aligned,
            expert_offsets,
            expert_real_counts,
            expert_input,
        ) = ctx.saved_tensors

        total_m = grouped_layout.shape[0]
        d_model = ctx._d_model
        n_tokens = ctx._n_tokens
        n_local_experts = ctx._n_local_experts
        device = grad_output.device
        use_fp4 = ctx._use_fp4
        fp4_gran_k = ctx._fp4_gran_k

        real_mask = grouped_layout >= 0
        real_token_ids = sorted_token_ids_aligned[real_mask]
        real_weights = sorted_weights_aligned[real_mask]

        # Recompute forward GEMMs (memory-efficient)
        up_output, down_output = _run_expert_gemms(
            sorted_input,
            grouped_layout,
            ctx._up_fp8,
            ctx._up_scales,
            ctx._down_fp8,
            ctx._down_scales,
            use_fp4=use_fp4,
            fp4_gran_k=fp4_gran_k,
            preserve_up_output=True,
        )
        intermediate_size = up_output.shape[1]

        # 1. Reverse the scatter: grad_output → assignment-level gradients
        # Map assignment-level grads into grouped layout
        grad_down = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
        gathered_with_triton = False
        if os.getenv("MESH_DEEPGEMM_TRITON_ROUTING", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            try:
                from mesh.participant.backends.spark_native.graph.triton_moe_routing import weighted_gather

                gathered_with_triton = weighted_gather(
                    grad_output,
                    sorted_token_ids_aligned,
                    sorted_weights_aligned,
                    grouped_layout,
                    grad_down,
                )
            except Exception:
                gathered_with_triton = False
        if not gathered_with_triton:
            grad_down.zero_()
            grad_down[real_mask] = (
                grad_output[real_token_ids] * real_weights.unsqueeze(1).to(grad_output.dtype)
            ).bfloat16()

        # 2. Backward through down_proj: grad_h_act = grad_down @ W_down
        fp8_grad_down, gd_scales = _cast_activation_to_fp8(
            grad_down,
            gran_k=fp4_gran_k,
        )
        grad_h_act = torch.empty(total_m, intermediate_size, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_down, gd_scales),
                (ctx._down_t_fp8, ctx._down_t_scales),
                grad_h_act,
                grouped_layout,
            )

        # 3. relu² backward and reuse the dead up_output buffer for h_activated.
        up_output.clamp_min_(0)
        grad_h = grad_h_act.mul_(up_output).mul_(2.0)
        h_activated = up_output.mul_(up_output)

        # 4. Backward through up_proj: grad_input_grouped = grad_h @ W_up
        fp8_grad_h, gh_scales = _cast_activation_to_fp8(
            grad_h,
            gran_k=fp4_gran_k,
        )
        grad_input_grouped = torch.empty(total_m, d_model, dtype=torch.bfloat16, device=device)
        if use_fp4:
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
                recipe_a=(1, fp4_gran_k),
                recipe_b=(1, fp4_gran_k),
            )
        else:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                (fp8_grad_h, gh_scales),
                (ctx._up_t_fp8, ctx._up_t_scales),
                grad_input_grouped,
                grouped_layout,
            )

        # 5. Scatter grad_input back: grouped rows → source tokens.
        grad_expert_input = torch.zeros(n_tokens, d_model, dtype=ctx._input_dtype, device=device)
        scattered_with_triton = False
        if os.getenv("MESH_DEEPGEMM_TRITON_GRAD_SCATTER", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            try:
                from mesh.participant.backends.spark_native.graph.triton_moe_routing import scatter_add

                scattered_with_triton = scatter_add(
                    grad_input_grouped.to(ctx._input_dtype),
                    sorted_token_ids_aligned,
                    grouped_layout,
                    grad_expert_input,
                )
            except Exception:
                scattered_with_triton = False
        if not scattered_with_triton:
            grad_expert_input.index_add_(
                0, real_token_ids, grad_input_grouped[real_mask].to(ctx._input_dtype)
            )

        # 6. Expert weight gradients → staging buffers
        # dW_up[g] = grad_h[g]^T @ sorted_input[g]
        # dW_down[g] = grad_down[g]^T @ h_activated[g]
        skip_owned_dw = os.getenv("MESH_DEEPGEMM_SKIP_OWNED_DW", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        direct_up_master = ctx._direct_up_master
        direct_down_master = ctx._direct_down_master
        direct_apply = direct_up_master is not None and direct_down_master is not None
        if (ctx._staging_up is not None or direct_apply) and not skip_owned_dw:

            def _accumulate_owned_dw() -> None:
                dw_with_triton = False
                if os.getenv("MESH_DEEPGEMM_TRITON_DW", "0").lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                ):
                    try:
                        from mesh.participant.backends.spark_native.graph.triton_moe_dw import accumulate_owned_dw

                        dw_with_triton = accumulate_owned_dw(
                            sorted_input,
                            grad_h,
                            grad_down,
                            h_activated,
                            expert_offsets,
                            expert_real_counts,
                            ctx._staging_up,
                            ctx._staging_down,
                        )
                    except Exception:
                        logger.exception(
                            "[moe_deepgemm] Triton owned dW failed; falling back to padded bmm"
                        )
                        dw_with_triton = False

                if dw_with_triton:
                    return

                counts_cpu = ctx._expert_counts_cpu
                offsets_cpu = ctx._expert_offsets_cpu
                if not counts_cpu or not offsets_cpu:
                    counts_cpu = tuple(int(x) for x in expert_real_counts.tolist())
                    offsets_cpu = tuple(int(x) for x in expert_offsets.tolist())
                CHUNK = max(1, _OWNED_DW_CHUNK)

                for chunk_start in range(0, n_local_experts, CHUNK):
                    chunk_end = min(chunk_start + CHUNK, n_local_experts)
                    chunk_counts = counts_cpu[chunk_start:chunk_end]
                    chunk_offsets = offsets_cpu[chunk_start:chunk_end]

                    if not any(c > 0 for c in chunk_counts):
                        continue

                    max_t = max(chunk_counts)
                    n_chunk = chunk_end - chunk_start

                    batch_inp = torch.zeros(
                        n_chunk, max_t, d_model, dtype=torch.bfloat16, device=device
                    )
                    batch_gh = torch.zeros(
                        n_chunk,
                        max_t,
                        intermediate_size,
                        dtype=torch.bfloat16,
                        device=device,
                    )

                    for local_i in range(n_chunk):
                        c = chunk_counts[local_i]
                        if c == 0:
                            continue
                        off = chunk_offsets[local_i]
                        batch_inp[local_i, :c] = sorted_input[off : off + c]
                        batch_gh[local_i, :c] = grad_h[off : off + c]

                    grad_up_chunk = torch.bmm(batch_gh.transpose(1, 2), batch_inp)
                    del batch_inp, batch_gh

                    if direct_apply:
                        direct_up_master[chunk_start:chunk_end].add_(
                            grad_up_chunk,
                            alpha=-float(ctx._direct_expert_lr),
                        )
                    else:
                        # Staging layout is (n_owned, d_in, hidden), transposed from
                        # grad_up_chunk which is (n_local, intermediate, d_model).
                        ctx._staging_up[chunk_start:chunk_end].add_(grad_up_chunk.transpose(1, 2))
                    del grad_up_chunk

                    batch_gd = torch.zeros(
                        n_chunk, max_t, d_model, dtype=torch.bfloat16, device=device
                    )
                    batch_ha = torch.zeros(
                        n_chunk,
                        max_t,
                        intermediate_size,
                        dtype=torch.bfloat16,
                        device=device,
                    )

                    for local_i in range(n_chunk):
                        c = chunk_counts[local_i]
                        if c == 0:
                            continue
                        off = chunk_offsets[local_i]
                        batch_gd[local_i, :c] = grad_down[off : off + c]
                        batch_ha[local_i, :c] = h_activated[off : off + c]

                    grad_down_chunk = torch.bmm(batch_gd.transpose(1, 2), batch_ha)
                    del batch_gd, batch_ha

                    if direct_apply:
                        direct_down_master[chunk_start:chunk_end].add_(
                            grad_down_chunk,
                            alpha=-float(ctx._direct_expert_lr),
                        )
                    else:
                        ctx._staging_down[chunk_start:chunk_end].add_(
                            grad_down_chunk.transpose(1, 2)
                        )
                    del grad_down_chunk

            async_owned_dw = ctx._d2h_stream is not None and os.getenv(
                "MESH_DEEPGEMM_ASYNC_OWNED_DW", "0"
            ).lower() in ("1", "true", "yes", "on")
            if async_owned_dw:
                current_stream = torch.cuda.current_stream(device)
                dw_stream = ctx._d2h_stream
                dw_stream.wait_stream(current_stream)
                for tensor in (
                    sorted_input,
                    grad_h,
                    grad_down,
                    h_activated,
                    expert_offsets,
                    expert_real_counts,
                    ctx._staging_up if ctx._staging_up is not None else direct_up_master,
                    ctx._staging_down if ctx._staging_down is not None else direct_down_master,
                ):
                    tensor.record_stream(dw_stream)
                with torch.cuda.stream(dw_stream):
                    _accumulate_owned_dw()
                    if ctx._d2h_event is not None:
                        ctx._d2h_event.record(dw_stream)
            else:
                _accumulate_owned_dw()
                if ctx._d2h_event is not None:
                    ctx._d2h_event.record(torch.cuda.current_stream(device))
            ctx._dirty_flag_holder[0] = True

        # 7. Router weight gradient in sorted-assignment order.
        real_positions = real_mask.nonzero(as_tuple=False).flatten()
        grad_sorted_wts = torch.empty(
            real_positions.numel(), dtype=sorted_weights_aligned.dtype, device=device
        )
        router_chunk = 8192
        for start in range(0, real_positions.numel(), router_chunk):
            end = min(start + router_chunk, real_positions.numel())
            pos = real_positions[start:end]
            tids = sorted_token_ids_aligned.index_select(0, pos)
            grad_sorted_wts[start:end] = (
                (
                    grad_output.index_select(0, tids).to(torch.bfloat16)
                    * down_output.index_select(0, pos)
                )
                .sum(dim=-1)
                .to(sorted_weights_aligned.dtype)
            )

        # Return grads for all 24 inputs
        return (
            grad_expert_input,  # expert_input
            None,  # sorted_eids
            None,  # sorted_tids
            grad_sorted_wts,  # sorted_wts
            None,
            None,  # cache_up_fp8, cache_up_scales
            None,
            None,  # cache_down_fp8, cache_down_scales
            None,
            None,  # cache_up_t_fp8, cache_up_t_scales
            None,
            None,  # cache_down_t_fp8, cache_down_t_scales
            None,  # n_local_experts
            None,
            None,
            None,
            None,
            None,  # staging_up/down, d2h_stream/event, dirty_flag
            None,  # owned_expert_ids_tensor
            None,  # use_fp4
            None,  # fp4_gran_k
            None,  # direct_up_master
            None,  # direct_down_master
            None,  # direct_expert_lr
        )


def deepgemm_owned_forward(
    expert_input: torch.Tensor,
    owned_eids: torch.Tensor,
    owned_tids: torch.Tensor,
    owned_wts: torch.Tensor,
    cache: DeepGEMMExpertCache,
    staging_up: torch.Tensor | None,
    staging_down: torch.Tensor | None,
    d2h_stream: torch.cuda.Stream | None,
    d2h_event: torch.cuda.Event | None,
    dirty_flag_holder: list[bool] | None,
    owned_expert_ids: list[int] | None,
    direct_up_master: torch.Tensor | None = None,
    direct_down_master: torch.Tensor | None = None,
    direct_expert_lr: float = 0.0,
) -> torch.Tensor:
    """FP8 grouped GEMM for owned experts with staging backward.

    Args:
        expert_input: (n_tokens, d_model) — all tokens (owned assignments index into this)
        owned_eids: (n_assignments,) — global expert IDs for owned assignments
        owned_tids: (n_assignments,) — token indices for owned assignments
        owned_wts: (n_assignments,) — routing weights for owned assignments
        cache: FP8 weight cache with owned-only weights + global_to_local mapping
        staging_up/down: GPU staging buffers for dW accumulation
        d2h_stream/event: CUDA stream/event for async staging ops
        dirty_flag_holder: [bool] flag for staging dirty tracking
        owned_expert_ids: list of global expert IDs (for staging index mapping)

    Returns:
        (n_tokens, d_model) — contribution from owned experts only
    """
    # Remap global expert IDs to local cache indices (fully vectorized)
    local_eids = cache._g2l_tensor[owned_eids]

    # Sort by local expert ID for grouped layout
    sort_idx = local_eids.argsort(stable=False)
    sorted_local_eids = local_eids[sort_idx]
    sorted_tids = owned_tids[sort_idx]
    sorted_wts = owned_wts[sort_idx]

    n_local = cache.up_fp8.shape[0]

    return _DeepGEMMOwnedStagingFn.apply(
        expert_input,
        sorted_local_eids,
        sorted_tids,
        sorted_wts,
        cache.up_fp8,
        cache.up_scales,
        cache.down_fp8,
        cache.down_scales,
        cache.up_t_fp8,
        cache.up_t_scales,
        cache.down_t_fp8,
        cache.down_t_scales,
        n_local,
        staging_up,
        staging_down,
        d2h_stream,
        d2h_event,
        dirty_flag_holder,
        None,
        cache.use_fp4,
        cache.fp4_gran_k,
        direct_up_master,
        direct_down_master,
        direct_expert_lr,
    )
