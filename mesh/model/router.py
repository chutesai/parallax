"""Sigmoid top-k router with bias-based load balancing.

Design:
- Gate values use sigmoid (not softmax) — each expert's score is independent.
- Top-k selection uses logits + learned bias, but final gate values use raw sigmoid.
- This decouples "which experts are selected" from "how much weight they get".
- Load balancing adjusts the bias to steer underutilized experts into selection.
"""

from __future__ import annotations

import math
import os
import hashlib
import json
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from mesh.model.hash_router import HashRouterSpec
from mesh.model.hash_router import routing_dump as _hash_routing_dump
from mesh.model.recompute_guard import is_recompute as _hash_is_recompute


def quantile_balancing_dual_update(
    scores: torch.Tensor,
    k: int,
    beta: torch.Tensor,
    *,
    update_beta: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k under a committed quantile bias and estimate its successor.

    This is the dual coordinate-descent update used by Megatron's Quantile
    Balancing implementation. ``beta`` is a selection-only price: mixture
    weights continue to use the raw router logits.
    """

    if scores.ndim != 2:
        raise ValueError("quantile balancing scores must be [tokens, experts]")
    num_tokens, num_experts = scores.shape
    if beta.shape != (num_experts,):
        raise ValueError("quantile balancing beta must have one value per expert")
    if not 0 < int(k) < num_experts:
        raise ValueError("quantile balancing requires 0 < k < num_experts")

    topk_result = (scores - beta).topk(int(k) + 1, dim=1)
    indices = topk_result.indices[:, :-1]
    if not update_beta:
        return indices, beta
    column_target = float(num_tokens * int(k)) / float(num_experts)
    alpha = topk_result.values[:, -1:]
    beta_local = _fractional_descending_order_statistic(
        scores - alpha,
        column_target,
        fallback=beta,
    )
    return indices, beta_local.contiguous()


def _fractional_descending_order_statistic(
    values: torch.Tensor,
    target_count: float,
    *,
    valid_mask: torch.Tensor | None = None,
    fallback: torch.Tensor | None = None,
) -> torch.Tensor:
    """Interpolate the dual threshold at a fractional selected-column count."""

    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("quantile order statistic requires [tokens, columns]")
    if not math.isfinite(float(target_count)) or target_count <= 0.0:
        raise ValueError("quantile target count must be finite and positive")
    if valid_mask is None:
        valid = torch.ones_like(values, dtype=torch.bool)
    else:
        if valid_mask.shape != values.shape:
            raise ValueError("quantile valid mask must match values")
        valid = valid_mask.to(device=values.device, dtype=torch.bool)
    valid_count = valid.sum(dim=0)
    # Only the two rows around target_count are consumed below. Retaining a
    # complete token-axis sort wastes O(tokens * columns) workspace and can
    # become the peak allocation at production microbatch sizes. A sorted
    # top-k prefix contains the same order statistics, including for columns
    # whose valid count is capped below the requested position.
    ordered_count = min(
        values.shape[0],
        int(math.ceil(float(target_count))) + 1,
    )
    ordered = values.masked_fill(~valid, -torch.inf).topk(
        ordered_count,
        dim=0,
        largest=True,
        sorted=True,
    ).values
    maximum = (valid_count - 1).clamp_min(0).to(dtype=torch.float32)
    position = torch.full_like(maximum, float(target_count)).minimum(maximum)
    lower = position.floor().long()
    upper = position.ceil().long()
    columns = torch.arange(values.shape[1], device=values.device)
    lower_value = ordered[lower, columns]
    upper_value = ordered[upper, columns]
    fraction = position - lower.float()
    result = lower_value.lerp(upper_value, fraction)
    missing = valid_count.eq(0)
    if fallback is not None:
        if fallback.shape != result.shape:
            raise ValueError("quantile fallback shape mismatch")
        result = torch.where(missing, fallback.to(result), result)
    elif bool(missing.any()):
        raise ValueError("quantile column has no eligible observations")
    return result.contiguous()


def semantic_quantile_balancing_dual_update(
    scores: torch.Tensor,
    *,
    aligned_rows: int,
    free_rows: int,
    aligned_beta: torch.Tensor,
    free_beta: torch.Tensor,
    update_beta: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantile-balance aligned rows and lane-local free rows independently.

    ``scores`` uses ``[tokens, semantic_rows, owner_lanes]`` geometry. The
    aligned selector targets ``aligned_rows / semantic_rows`` for every shared
    row. Each free selector targets ``free_rows / semantic_rows`` for every
    row in its lane, after excluding rows selected by the aligned selector.
    """

    if scores.ndim != 3:
        raise ValueError("semantic QB scores must be [tokens, rows, lanes]")
    token_count, row_count, lane_count = scores.shape
    if token_count < 2:
        raise ValueError("semantic QB requires at least two tokens")
    if not 0 < int(aligned_rows) < row_count:
        raise ValueError("semantic QB aligned row count is invalid")
    if not 0 < int(free_rows) < row_count - int(aligned_rows):
        raise ValueError(
            "semantic QB requires one unselected row beyond the free quota"
        )
    if aligned_beta.shape != (row_count,):
        raise ValueError("semantic QB aligned beta shape mismatch")
    if free_beta.shape != (row_count, lane_count):
        raise ValueError("semantic QB free beta shape mismatch")

    shared_scores = scores.mean(dim=-1)
    aligned_adjusted = shared_scores - aligned_beta
    aligned_top = aligned_adjusted.topk(int(aligned_rows) + 1, dim=1)
    aligned_ids = aligned_top.indices[:, : int(aligned_rows)]

    excluded = torch.zeros(
        token_count,
        row_count,
        dtype=torch.bool,
        device=scores.device,
    )
    excluded.scatter_(1, aligned_ids, True)
    free_adjusted = (scores - free_beta).masked_fill(
        excluded.unsqueeze(-1), -torch.inf
    )
    free_top = free_adjusted.topk(int(free_rows) + 1, dim=1)
    free_ids = free_top.indices[:, : int(free_rows)]

    if not update_beta:
        return aligned_ids, free_ids, aligned_beta, free_beta

    aligned_alpha = aligned_top.values[:, -1:]
    aligned_target = _fractional_descending_order_statistic(
        shared_scores - aligned_alpha,
        float(token_count * int(aligned_rows)) / float(row_count),
        fallback=aligned_beta,
    )

    free_alpha = free_top.values[:, -1:, :]
    free_residual = scores - free_alpha
    free_valid = (~excluded).unsqueeze(-1).expand_as(free_residual)
    free_target = _fractional_descending_order_statistic(
        free_residual.reshape(token_count, row_count * lane_count),
        float(token_count * int(free_rows)) / float(row_count),
        valid_mask=free_valid.reshape(token_count, row_count * lane_count),
        fallback=free_beta.reshape(-1),
    ).view(row_count, lane_count)
    return aligned_ids, free_ids, aligned_target, free_target


class SigmoidRouter(nn.Module):
    """Sigmoid top-k router with learned expert bias for load balancing.

    Args:
        d_model: Input dimension.
        n_experts: Number of routed experts.
        top_k: Number of experts selected per token.
        scaling_factor: Multiplicative scaling of final gate values.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int,
        scaling_factor: float = 1.0,
        *,
        router_type: str = "linear",
        routing_dim: int | None = None,
        prototypes_per_expert: int = 1,
        prototype_temperature: float = 1.0,
        normalize_input: bool = False,
        norm_eps: float = 1e-6,
        selection_mode: str = "global_topk",
        semantic_lanes: int = 0,
        semantic_aligned_rows: int = 0,
        semantic_free_rows: int = 0,
        load_balancing: str = "adaptive_bias",
        quantile_ema: float = 0.9,
        fp32_logits: bool = False,
        z_loss_coef: float = 0.0,
        hash_spec: HashRouterSpec | None = None,
        hash_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.router_avg_family = os.environ.get("MESH_TRUNK_ROUTER_FAMILY", "0") == "1"
        if self.router_avg_family:
            if os.environ.get("MESH_ROUTER_FAA", "0") != "0":
                raise ValueError("router_avg requires MESH_ROUTER_FAA=0")
            if (router_type, selection_mode) != ("linear", "global_topk") or load_balancing not in {"adaptive_bias", "quantile"}:
                raise ValueError("router_avg requires linear global_topk adaptive_bias or quantile routers")
            fp32_logits, z_loss_coef = True, 1e-4
        # WP3 (2026-09-14): ``fp32_logits`` computes the linear gate and every
        # selection score in fp32 (the gate values handed to the experts keep
        # the input dtype); ``z_loss_coef`` > 0 adds coef * mean_tokens
        # logsumexp(logits)^2 to the layer's auxiliary loss (ST-MoE router
        # z-loss) and records the raw statistic as ``last_router_z_loss``.
        self.fp32_logits = bool(fp32_logits)
        self.z_loss_coef = float(z_loss_coef)
        if self.z_loss_coef < 0.0:
            raise ValueError("z_loss_coef must be >= 0")
        self.last_aux_loss: torch.Tensor | None = None  # never set by the z-loss
        self.last_router_z_loss: torch.Tensor | None = None  # raw mean_tokens logsumexp^2
        self.last_router_z_penalty: torch.Tensor | None = None  # coef x raw, layer-averaged by the model
        if not 0 < top_k <= n_experts:
            raise ValueError(f"top_k must be in [1, n_experts], got {top_k}")
        if router_type not in {"linear", "factorized_linear"}:
            raise ValueError(f"unsupported router_type={router_type!r}")
        if prototypes_per_expert <= 0:
            raise ValueError("prototypes_per_expert must be positive")
        if prototype_temperature <= 0.0:
            raise ValueError("prototype_temperature must be positive")
        if selection_mode not in {"global_topk", "semantic_quota", "hash"}:
            raise ValueError(f"unsupported selection_mode={selection_mode!r}")
        if load_balancing not in {"adaptive_bias", "quantile"}:
            raise ValueError(f"unsupported load_balancing={load_balancing!r}")
        if selection_mode == "hash":
            # Fixed selection: no balancing acts on it. Quantile balancing is
            # refused outright (its beta state would be dead weight in the
            # trunk lane); adaptive_bias stays the nominal value but
            # ``adjust_bias`` is a no-op and ``expert_bias`` never feeds a
            # selection (see docs/ops/HASH_ROUTER.md, "inert paths").
            if hash_spec is None:
                raise ValueError("hash selection requires a HashRouterSpec")
            if load_balancing != "adaptive_bias":
                raise ValueError(
                    "hash selection has no load balancing; keep "
                    "load_balancing='adaptive_bias' (inert)"
                )
            if int(hash_spec.top_k) != int(top_k) or int(hash_spec.n_experts) != int(n_experts):
                raise ValueError(
                    "hash spec geometry mismatch: spec top_k/n_experts "
                    f"{hash_spec.top_k}/{hash_spec.n_experts} vs router {top_k}/{n_experts}"
                )
        if not 0.0 <= float(quantile_ema) < 1.0:
            raise ValueError("quantile_ema must be in [0, 1)")
        if selection_mode == "semantic_quota":
            if semantic_lanes <= 1:
                raise ValueError("semantic quota routing requires at least two lanes")
            if n_experts % semantic_lanes != 0:
                raise ValueError("semantic lanes must evenly divide n_experts")
            if semantic_aligned_rows <= 0 or semantic_free_rows <= 0:
                raise ValueError(
                    "semantic quota routing requires positive aligned and free rows"
                )
            n_rows = n_experts // semantic_lanes
            if semantic_aligned_rows + semantic_free_rows > n_rows:
                raise ValueError("semantic quota exceeds available rows")
            if (
                load_balancing == "quantile"
                and semantic_aligned_rows + semantic_free_rows >= n_rows
            ):
                raise ValueError(
                    "semantic QB requires one row beyond the aligned/free quota"
                )
            expected_top_k = semantic_lanes * (
                semantic_aligned_rows + semantic_free_rows
            )
            if top_k != expected_top_k:
                raise ValueError(
                    "semantic quota top_k must equal lanes * (aligned + free): "
                    f"got top_k={top_k}, expected={expected_top_k}"
                )
        self.n_experts = n_experts
        self.top_k = top_k
        self.scaling_factor = scaling_factor
        self.d_model = int(d_model)
        self.router_type = router_type
        self.routing_dim = int(routing_dim or d_model)
        self.prototypes_per_expert = int(prototypes_per_expert)
        self.prototype_temperature = float(prototype_temperature)
        self.normalize_input = bool(normalize_input or router_type == "factorized_linear")
        self.norm_eps = float(norm_eps)
        self.selection_mode = str(selection_mode)
        self.semantic_lanes = int(semantic_lanes)
        self.semantic_aligned_rows = int(semantic_aligned_rows)
        self.semantic_free_rows = int(semantic_free_rows)
        self.load_balancing = str(load_balancing)
        self.quantile_ema = float(quantile_ema)

        if router_type == "linear":
            self.gate = nn.Linear(d_model, n_experts, bias=False,
                                  **({"dtype": torch.float32} if self.router_avg_family else {}))
            self.register_module("query_proj", None)
            self.register_parameter("expert_keys", None)
        else:
            self.register_module("gate", None)
            self.query_proj = nn.Linear(d_model, self.routing_dim, bias=False)
            self.expert_keys = nn.Parameter(
                torch.empty(n_experts, self.prototypes_per_expert, self.routing_dim)
            )
            # q components have unit-scale variance after the normalized input
            # projection. Unit-scale keys plus 1/sqrt(d_r) keep initial logits
            # O(1), avoiding the near-uniform sigmoid regime.
            nn.init.normal_(self.expert_keys, mean=0.0, std=1.0)
        # Selection-only bias: feeds topk indices (non-differentiable) and is
        # updated exclusively via the no-grad load-balance rule in adjust_bias().
        # requires_grad=False keeps it out of DDP grad reduction, enabling
        # find_unused_parameters=False (it was the only unused param).
        self.expert_bias = nn.Parameter(
            torch.zeros(n_experts, **({"dtype": torch.float32}
                        if os.environ.get("MESH_ROUTER_FAA", "0") == "1" else {})),
            requires_grad=False)
        if self.load_balancing == "quantile":
            qb_width = n_experts
            if self.selection_mode == "semantic_quota":
                qb_width += n_experts // self.semantic_lanes
            self.register_buffer("qb_beta", torch.zeros(qb_width, dtype=torch.float32))
            self.register_buffer(
                "qb_beta_accum",
                torch.zeros(qb_width, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "qb_beta_count",
                torch.zeros((), dtype=torch.long),
                persistent=False,
            )
        else:
            self.register_buffer("qb_beta", None)
            self.register_buffer("qb_beta_accum", None, persistent=False)
            self.register_buffer("qb_beta_count", None, persistent=False)

        # Load tracking buffers (not saved in state_dict by default).
        if self.router_avg_family:
            self.gate.float()
            self.expert_bias.data = self.expert_bias.data.float()
            self.register_buffer("router_avg_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False)
            self.register_buffer("router_avg_tokens", torch.zeros((), dtype=torch.float32), persistent=False)
            self.register_buffer("router_avg_probe", torch.zeros(64, d_model, dtype=torch.float32), persistent=False)
            self.register_buffer("router_avg_probe_rows", torch.zeros((), dtype=torch.int64), persistent=False)
        self.register_buffer("expert_load_counts", torch.zeros(n_experts), persistent=False)
        self.register_buffer("expert_gate_mass", torch.zeros(n_experts), persistent=False)
        self.register_buffer(
            "consecutive_underload",
            torch.zeros(n_experts, dtype=torch.long),
            persistent=False,
        )

        # Fixed ("hash") selection table: [vocab, top_k] uint8/int16, rebuilt
        # from (counts, seed, layer) at construction and NEVER persistent
        # (state_dict / checkpoints / export coverage must not see it:
        # LAUNCH_CEREMONY row 131).
        self.hash_spec = hash_spec if selection_mode == "hash" else None
        self.hash_layer_index = int(hash_layer_index)
        self.hash_checksum: str | None = None
        self.hash_expected_load_cv: float | None = None
        self.hash_saturation_max_token_share: float | None = None
        self.hash_saturation_ratio: float | None = None
        self.hash_build_stats: dict | None = None
        if self.hash_spec is not None:
            table_np, stats = self.hash_spec.table(self.hash_layer_index)
            self.register_buffer(
                "hash_table", torch.from_numpy(table_np.copy()), persistent=False
            )
            self.register_buffer(
                "hash_expected_load_share",
                torch.from_numpy(stats["expected_load_share"].astype("float32")),
                persistent=False,
            )
            self.hash_checksum = self.hash_spec.checksum
            self.hash_expected_load_cv = float(stats["expected_load_cv"])
            self.hash_saturation_max_token_share = float(stats["max_token_share"])
            self.hash_saturation_ratio = float(stats["saturation_ratio"])
            self.hash_build_stats = {
                k: v for k, v in stats.items() if k != "expected_load_share"
            }
        else:
            self.register_buffer("hash_table", None, persistent=False)
            self.register_buffer("hash_expected_load_share", None, persistent=False)

        # Telemetry buffers for architecture ablations.
        self.register_buffer("routing_entropy", torch.tensor(0.0), persistent=False)
        self.register_buffer("activation_freq_ema", torch.zeros(n_experts), persistent=False)
        self._ema_initialized = False
        self._ema_decay = 0.99
        self._telemetry_fresh = False  # True after update_telemetry, cleared on next forward
        self._load_recording_enabled = True
        self._last_logit_abs_mean: torch.Tensor | None = None
        self._last_logit_abs_max: torch.Tensor | None = None
        self._last_sigmoid_saturation: torch.Tensor | None = None
        self._last_selected_weight_entropy: torch.Tensor | None = None
        self._last_topk_margin: torch.Tensor | None = None
        self._last_semantic_oracle_overlap: torch.Tensor | None = None
        self._last_semantic_affinity_regret: torch.Tensor | None = None
        self._last_semantic_lane_mass_max_error: torch.Tensor | None = None
        self._last_semantic_lane_count_max_error: torch.Tensor | None = None
        self._last_semantic_aligned_row_load_cv: torch.Tensor | None = None
        self._last_semantic_free_row_load_cv_mean: torch.Tensor | None = None
        self._last_semantic_free_row_load_cv_max: torch.Tensor | None = None
        self._last_min_owned_forced_fraction: torch.Tensor | None = None
        self._last_min_owned_oracle_overlap: torch.Tensor | None = None
        self._last_min_owned_affinity_regret: torch.Tensor | None = None
        self._last_min_owned_selection_score_regret: torch.Tensor | None = None
        self._faa_owned = False
        self.faa_version = -1
        self._faa_recording = False
        self._faa_token_mask = None
        for name in ("T", "F", "C", "Q"):
            self.register_buffer("faa_" + name, None, persistent=False)
        if os.environ.get("MESH_ROUTER_FAA", "0") == "1":
            self.faa_owned = True

    def _apply(self, fn, recurse=True):
        """router_avg family: every floating tensor of THIS module (the fp32
        gate, the fleet-averaged balancing bias and the load/probe counters) keeps fp32
        through ``model.bfloat16()`` / ``.to(dtype)``; device moves still apply."""
        if not self.router_avg_family:
            return super()._apply(fn, recurse=recurse)
        def keep_fp32(tensor):
            converted = fn(tensor)
            if tensor.is_floating_point() and converted.dtype != torch.float32:
                if tensor.is_meta:
                    return converted.float()
                # Preserve the original values through model.bfloat16()/to().
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted
        return super()._apply(keep_fp32, recurse=recurse)

    @property
    def faa_owned(self) -> bool:
        return self._faa_owned

    @faa_owned.setter
    def faa_owned(self, value: bool) -> None:
        if value:
            self.faa_parameters()
            if self.selection_mode != "global_topk":
                raise ValueError("router FAA requires global_topk selection")
        self._faa_owned = bool(value)

    def faa_parameters(self) -> OrderedDict[str, nn.Parameter]:
        """Canonical order; selection bias is authority-owned, not differentiable."""
        if self.router_type != "linear":
            raise ValueError("router FAA supports linear routers only")
        return OrderedDict((("gate.weight", self.gate.weight),
                            ("expert_bias", self.expert_bias)))

    def faa_layout(self) -> dict:
        entries = [[n, list(p.shape), str(p.dtype)] for n, p in self.faa_parameters().items()]
        digest = hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
        return {"entries": entries, "sha256": digest}

    @torch.no_grad()
    def install_faa_bundle(self, weights: dict[str, torch.Tensor], version: int) -> None:
        """Validate the complete layer before copying into graph-stable storage."""
        params = self.faa_parameters()
        if self.selection_mode != "global_topk":
            raise ValueError("router FAA requires global_topk selection")
        if type(version) is not int or version < 0 or version < self.faa_version:
            raise ValueError("invalid router FAA version")
        if set(weights) != set(params):
            raise ValueError("router FAA parameter coverage mismatch")
        for name, param in params.items():
            value = weights[name]
            if (value.shape != param.shape or not value.is_floating_point()
                    or not bool(torch.isfinite(value).all())
                    or not bool(torch.isfinite(value.to(param)).all())):
                raise ValueError("invalid router FAA weight: " + name)
            if version == self.faa_version and not torch.equal(param, value.to(param)):
                raise ValueError("conflicting router FAA version replay")
        for name, param in params.items():
            param.copy_(weights[name])
        self.faa_owned = True
        self.faa_version = version

    def set_faa_recording(self, enabled: bool) -> None:
        if enabled and not self.faa_owned:
            raise ValueError("FAA recording requires FAA ownership")
        if enabled and self.faa_T is None:
            device = self.expert_bias.device
            self.faa_T = torch.zeros((), device=device, dtype=torch.int64)
            self.faa_F = torch.zeros(self.n_experts, device=device, dtype=torch.float32)
            self.faa_C = torch.zeros(self.n_experts, device=device, dtype=torch.int64)
            self.faa_Q = torch.zeros(2, device=device, dtype=torch.float32)
        self._faa_recording = bool(enabled)

    def set_faa_token_mask(self, mask: torch.Tensor | None) -> None:
        """Mask objective samples, including packed-document padding/boundaries."""
        self._faa_token_mask = mask

    @torch.no_grad()
    def clear_faa_recording(self) -> None:
        for name in ("T", "F", "C", "Q"):
            value = getattr(self, "faa_" + name)
            if value is not None:
                value.zero_()

    def _faa_route(self, x: torch.Tensor, record_load: bool):
        # Stable sort defines descending score, then ascending expert id.
        # Disable autocast for all routing arithmetic.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self._compute_logits_impl(x.float(), fp32=True)
            scores = logits + self.expert_bias.float()
            indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :self.top_k]
            sigmoid = logits.sigmoid()
            selected = sigmoid.gather(1, indices)
            weights = selected / selected.sum(-1, keepdim=True).clamp_min(1e-6)
            weights = weights * self.scaling_factor
            mask = self._faa_token_mask
            valid = (torch.ones_like(logits[:, 0], dtype=torch.bool) if mask is None
                     else mask.reshape(-1).to(device=x.device, dtype=torch.bool))
            if valid.shape[0] != x.shape[0]:
                raise ValueError("router FAA token mask shape mismatch")
            if self.z_loss_coef > 0:
                z = torch.logsumexp(logits, -1).square()
                z = (z * valid).sum() / valid.sum().clamp_min(1)
                self.last_router_z_loss = z.detach()
                self.last_router_z_penalty = self.z_loss_coef * z if self.training and torch.is_grad_enabled() else None
            if (self._faa_recording and self.training and torch.is_grad_enabled()
                    and not _hash_is_recompute()):
                with torch.no_grad():
                    mass = valid.float()
                    self.faa_T.add_(valid.sum())
                    self.faa_F.add_((sigmoid * mass[:, None]).sum(0))
                    indicator = torch.zeros_like(logits, dtype=torch.int64)
                    indicator.scatter_(1, indices, 1)
                    self.faa_C.add_((indicator * valid[:, None]).sum(0))
                    normalized = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
                    entropy = -(normalized * normalized.clamp_min(1e-8).log()).sum(-1)
                    self.faa_Q.add_(torch.stack(((entropy * mass).sum(),
                                               (sigmoid.max(-1).values * mass).sum())))
            weights = weights.to(x.dtype)
        if (self.training and (self._load_recording_enabled or self.router_avg_family)) or record_load:
            self._update_load_counts(indices, weights, x.shape[0])
            self._telemetry_fresh = False
        return indices, weights, logits

    def _enforce_min_owned_selection(
        self,
        indices: torch.Tensor,
        selection_scores: torch.Tensor,
        gate_values: torch.Tensor,
        owned_expert_mask: torch.Tensor,
        *,
        minimum: int,
    ) -> torch.Tensor:
        """Repair global top-k routes that contain no locally owned expert.

        The repair substitutes the best owned expert under the router's actual
        selection score for the weakest selected expert. Gate magnitudes are
        still recomputed from raw logits by ``forward`` after the repair.
        """

        if minimum != 1:
            raise ValueError("minimum owned routing currently supports only 0 or 1")
        if self.selection_mode != "global_topk":
            raise ValueError("minimum owned routing requires global_topk selection")
        if owned_expert_mask.shape != (self.n_experts,):
            raise ValueError("owned_expert_mask must have shape (n_experts,)")
        if owned_expert_mask.dtype != torch.bool:
            raise ValueError("owned_expert_mask must be boolean")
        owned_expert_mask = owned_expert_mask.to(device=indices.device)
        selected_owned = owned_expert_mask.index_select(
            0, indices.reshape(-1)
        ).reshape_as(indices)
        must_repair = ~selected_owned.any(dim=1)

        owned_scores = selection_scores.masked_fill(
            ~owned_expert_mask.unsqueeze(0), -torch.inf
        )
        best_owned_score, best_owned_id = owned_scores.max(dim=1)
        selected_scores = selection_scores.gather(1, indices)
        victim_score, victim_slot = selected_scores.min(dim=1)

        candidate = indices.scatter(
            1,
            victim_slot.unsqueeze(1),
            best_owned_id.unsqueeze(1),
        )
        repaired = torch.where(must_repair.unsqueeze(1), candidate, indices)

        with torch.no_grad():
            original_affinity = gate_values.gather(1, indices).sum(dim=1)
            repaired_affinity = gate_values.gather(1, repaired).sum(dim=1)
            affinity_regret = (
                (original_affinity - repaired_affinity)
                / original_affinity.abs().clamp_min(1e-8)
            )
            score_regret = (victim_score - best_owned_score).clamp_min(0.0)
            forced = must_repair.float()
            self._last_min_owned_forced_fraction = forced.mean()
            self._last_min_owned_oracle_overlap = 1.0 - (
                forced.mean() / float(self.top_k)
            )
            self._last_min_owned_affinity_regret = (
                affinity_regret * forced
            ).sum() / forced.sum().clamp_min(1.0)
            self._last_min_owned_selection_score_regret = (
                score_regret * forced
            ).sum() / forced.sum().clamp_min(1.0)

        return repaired

    def compute_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute semantic logits without selection or load-buffer mutation.

        ``fp32_logits`` (config ``moe_router_fp32``) applies to EVERY router
        kind: the input, the gate / query projection and the expert keys are
        cast to fp32 and the whole computation runs with autocast disabled
        (casting the operands alone is not enough under autocast: the matmul
        or einsum would be re-cast to bf16), so the logits are an fp32 product
        and the z-loss is computed on them. Off, the historical path is
        byte-identical."""
        if self.faa_owned or getattr(self, "fp32_logits", False):
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self._compute_logits_impl(x.float(), fp32=True)
        return self._compute_logits_impl(x, fp32=False)

    def _compute_logits_impl(self, x: torch.Tensor, *, fp32: bool) -> torch.Tensor:
        if self.normalize_input:
            x = F.rms_norm(x, (x.shape[-1],), eps=self.norm_eps)
        if self.router_type == "linear":
            assert self.gate is not None
            if fp32:
                return F.linear(x, self.gate.weight.float())
            return self.gate(x)

        assert self.query_proj is not None and self.expert_keys is not None
        if fp32:
            query = F.linear(x, self.query_proj.weight.float())
            keys = self.expert_keys.float()
        else:
            query = self.query_proj(x)
            keys = self.expert_keys
        prototype_scores = torch.einsum("tr,epr->tep", query, keys)
        prototype_scores = prototype_scores / math.sqrt(float(self.routing_dim))
        if self.prototypes_per_expert == 1:
            return prototype_scores.squeeze(-1)
        temperature = self.prototype_temperature
        return temperature * torch.logsumexp(prototype_scores / temperature, dim=-1)

    def set_load_recording(self, enabled: bool) -> None:
        """Enable load-buffer updates without changing routing semantics."""
        self._load_recording_enabled = bool(enabled)

    def _semantic_qb_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.selection_mode != "semantic_quota" or self.qb_beta is None:
            raise RuntimeError("semantic QB state is unavailable")
        rows = self.n_experts // self.semantic_lanes
        return (
            self.qb_beta[:rows],
            self.qb_beta[rows:].view(rows, self.semantic_lanes),
        )

    @torch.no_grad()
    def apply_quantile_balance_target(self, target: torch.Tensor) -> torch.Tensor:
        """Commit one EMA-smoothed QB target and return the new flat state."""

        if self.faa_owned:
            return self.qb_beta
        if self.load_balancing != "quantile" or self.qb_beta is None:
            raise RuntimeError("quantile balance target applied to a non-QB router")
        if target.shape != self.qb_beta.shape:
            raise ValueError("quantile balance target shape mismatch")
        updated = self.qb_beta.float().mul(self.quantile_ema).add(
            target.float(), alpha=1.0 - self.quantile_ema
        )
        if self.selection_mode == "semantic_quota":
            rows = self.n_experts // self.semantic_lanes
            aligned = updated[:rows]
            free = updated[rows:].view(rows, self.semantic_lanes)
            aligned.sub_(aligned.mean())
            free.sub_(free.mean(dim=0, keepdim=True))
        else:
            updated.sub_(updated.mean())
        self.qb_beta.copy_(updated)
        return updated

    def _semantic_quota_route(
        self,
        logits: torch.Tensor,
        selection_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select aligned/free rows with fixed count and mass in every lane."""

        tokens = int(logits.shape[0])
        lanes = self.semantic_lanes
        n_rows = self.n_experts // lanes
        aligned_rows = self.semantic_aligned_rows
        free_rows = self.semantic_free_rows
        beta = float(aligned_rows) / float(aligned_rows + free_rows)

        row_logits = logits.view(tokens, n_rows, lanes)
        shared_logits = row_logits.mean(dim=-1)
        if self.load_balancing == "quantile":
            assert self.qb_beta_accum is not None
            assert self.qb_beta_count is not None
            aligned_beta, free_beta = self._semantic_qb_views()
            should_update = (
                self.training
                and torch.is_grad_enabled()
                and not _hash_is_recompute()
            )
            with torch.no_grad():
                aligned_ids, free_ids, aligned_target, free_target = (
                    semantic_quantile_balancing_dual_update(
                        row_logits.detach().float(),
                        aligned_rows=aligned_rows,
                        free_rows=free_rows,
                        aligned_beta=aligned_beta,
                        free_beta=free_beta,
                        update_beta=should_update,
                    )
                )
                if should_update:
                    self.qb_beta_accum.add_(
                        torch.cat((aligned_target, free_target.reshape(-1)))
                    )
                    self.qb_beta_count.add_(1)
        else:
            row_selection_scores = selection_scores.view(tokens, n_rows, lanes)
            shared_selection_scores = row_selection_scores.mean(dim=-1)
            aligned_ids = shared_selection_scores.topk(aligned_rows, dim=1).indices

        lane_ids = torch.arange(lanes, device=logits.device).view(1, 1, lanes)
        aligned_expert_ids = aligned_ids.unsqueeze(-1) * lanes + lane_ids
        aligned_affinity = torch.sigmoid(shared_logits.gather(1, aligned_ids))
        aligned_affinity = aligned_affinity / aligned_affinity.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)
        aligned_weights = aligned_affinity.unsqueeze(-1).expand(-1, -1, lanes)
        aligned_weights = aligned_weights * (beta / float(lanes))

        if self.load_balancing != "quantile":
            excluded = torch.zeros(
                tokens, n_rows, dtype=torch.bool, device=logits.device
            )
            excluded.scatter_(1, aligned_ids, True)
            free_selection_scores = row_selection_scores.masked_fill(
                excluded.unsqueeze(-1), -torch.inf
            )
            free_ids = free_selection_scores.topk(free_rows, dim=1).indices
        free_logits = row_logits.gather(1, free_ids)
        free_affinity = torch.sigmoid(free_logits)
        free_affinity = free_affinity / free_affinity.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)
        free_expert_ids = free_ids * lanes + lane_ids
        free_weights = free_affinity * ((1.0 - beta) / float(lanes))

        with torch.no_grad():
            aligned_count = torch.zeros(
                n_rows, dtype=torch.float32, device=logits.device
            )
            aligned_count.scatter_add_(
                0,
                aligned_ids.reshape(-1),
                torch.ones(aligned_ids.numel(), device=logits.device),
            )
            aligned_mean = aligned_count.mean().clamp_min(1e-12)
            self._last_semantic_aligned_row_load_cv = (
                aligned_count.std(unbiased=False) / aligned_mean
            )

            free_lane_offsets = (
                torch.arange(lanes, device=logits.device).view(1, 1, lanes)
                * n_rows
            )
            free_linear_ids = free_ids + free_lane_offsets
            free_count = torch.zeros(
                lanes * n_rows, dtype=torch.float32, device=logits.device
            )
            free_count.scatter_add_(
                0,
                free_linear_ids.reshape(-1),
                torch.ones(free_linear_ids.numel(), device=logits.device),
            )
            free_count = free_count.view(lanes, n_rows)
            free_cv = free_count.std(dim=1, unbiased=False) / free_count.mean(
                dim=1
            ).clamp_min(1e-12)
            self._last_semantic_free_row_load_cv_mean = free_cv.mean()
            self._last_semantic_free_row_load_cv_max = free_cv.max()

        indices = torch.cat(
            (aligned_expert_ids.flatten(1), free_expert_ids.flatten(1)), dim=1
        )
        weights = torch.cat(
            (aligned_weights.flatten(1), free_weights.flatten(1)), dim=1
        )
        return indices, weights * self.scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        record_load: bool = False,
        *,
        owned_expert_mask: torch.Tensor | None = None,
        min_owned_selections: int = 0,
        token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route tokens to top-k experts.

        Args:
            x: (batch, seq_len, d_model) or (n_tokens, d_model)
            record_load: If True, update load counts even in eval mode.
            token_ids: input token ids (any shape with n_tokens elements);
                required by ``hash`` selection, ignored by the other modes.

        Returns:
            indices: (n_tokens, top_k) — selected expert indices
            weights: (n_tokens, top_k) — normalized, scaled gate values
            logits: (n_tokens, n_experts) — raw gate logits (for diagnostics)
        """
        orig_shape = x.shape
        if x.dim() == 3:
            x = x.reshape(-1, orig_shape[-1])  # flatten to (n_tokens, d_model)

        if self.router_avg_family and self.training and torch.is_grad_enabled() and not _hash_is_recompute():
            with torch.no_grad():
                rows = min(64, x.shape[0])
                self.router_avg_probe[:rows].copy_(x[:rows].detach())
                self.router_avg_probe_rows.fill_(rows)
        if self.faa_owned:
            # min_owned_selections is unconditionally zero under FAA.
            return self._faa_route(x, record_load)
        logits = self.compute_logits(x)  # (n_tokens, n_experts)
        if self.selection_mode == "hash":
            if min_owned_selections:
                raise ValueError("min_owned_selections is inert under hash selection")
            return self._hash_route(x, logits, token_ids, record_load)
        # Router z-loss (WP3): the raw statistic is always recorded when the
        # coefficient is set; the differentiable penalty joins the auxiliary
        # loss only while training under grad.
        if getattr(self, "z_loss_coef", 0.0) > 0.0:
            z2 = torch.logsumexp(logits.float(), dim=-1).square().mean()
            self.last_router_z_loss = z2.detach()
            # The penalty is NOT a per-layer ``last_aux_loss`` term: the model
            # averages ``last_router_z_penalty`` over its routers so the
            # applied z-loss is coef x mean_layers(z), not coef x sum_layers.
            self.last_router_z_penalty = (
                self.z_loss_coef * z2 if (self.training and torch.is_grad_enabled()) else None
            )
        if logits.dtype != x.dtype:
            # fp32 router: selection scores stay fp32 below; the gate values the
            # experts consume keep the input dtype (kernels expect it).
            logits_score = logits
            logits = logits.to(x.dtype)
        else:
            logits_score = logits

        selection_width = min(self.n_experts, self.top_k + 1)
        if self.load_balancing == "quantile" and self.selection_mode == "global_topk":
            assert self.qb_beta is not None
            should_update = (
                self.training
                and torch.is_grad_enabled()
                and not _hash_is_recompute()
            )
            with torch.no_grad():
                logits_fp32 = logits_score.detach().float()
                oracle_indices, beta_local = quantile_balancing_dual_update(
                    logits_fp32,
                    self.top_k,
                    self.qb_beta,
                    update_beta=should_update,
                )
                if should_update:
                    assert self.qb_beta_accum is not None
                    assert self.qb_beta_count is not None
                    self.qb_beta_accum.add_(beta_local)
                    self.qb_beta_count.add_(1)
                selection_scores = logits_fp32 - self.qb_beta
                selected = torch.topk(selection_scores, selection_width, dim=-1)
        elif self.load_balancing == "quantile":
            # Hierarchical QB has separate aligned-row and lane-free prices,
            # so the unconstrained telemetry oracle remains raw global top-k.
            selection_scores = logits_score.detach().float()
            selected = torch.topk(selection_scores, selection_width, dim=-1)
            oracle_indices = selected.indices[:, : self.top_k]
        else:
            # Selection uses logits + bias (fp32 when the router is fp32).
            selection_scores = (
                logits_score + self.expert_bias.to(logits_score.dtype)
                if logits_score is not logits else logits + self.expert_bias
            )
            selected = torch.topk(selection_scores, selection_width, dim=-1)
            oracle_indices = selected.indices[:, : self.top_k]

        # Gate values use raw sigmoid (no bias influence on magnitude).
        gate_values = torch.sigmoid(logits)

        if self.selection_mode == "semantic_quota":
            indices, weights = self._semantic_quota_route(logits, selection_scores)
        else:
            indices = oracle_indices
            if min_owned_selections:
                if owned_expert_mask is None:
                    raise ValueError(
                        "min_owned_selections requires an owned_expert_mask"
                    )
                indices = self._enforce_min_owned_selection(
                    indices,
                    selection_scores,
                    gate_values,
                    owned_expert_mask,
                    minimum=int(min_owned_selections),
                )
            selected_gates = torch.gather(gate_values, 1, indices)
            gate_sum = selected_gates.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            weights = (selected_gates / gate_sum) * self.scaling_factor

        with torch.no_grad():
            normalized_weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            self._last_logit_abs_mean = logits.detach().float().abs().mean()
            self._last_logit_abs_max = logits.detach().float().abs().max()
            self._last_sigmoid_saturation = (
                (gate_values.detach() < 0.01) | (gate_values.detach() > 0.99)
            ).float().mean()
            self._last_selected_weight_entropy = -(
                normalized_weights.detach().float()
                * normalized_weights.detach().float().clamp_min(1e-8).log()
            ).sum(dim=-1).mean()
            self._last_topk_margin = (
                (selected.values[:, self.top_k - 1] - selected.values[:, self.top_k]).mean()
                if selection_width > self.top_k
                else logits.new_tensor(float("nan"))
            )
            if self.selection_mode == "semantic_quota":
                quota_mask = torch.zeros_like(logits, dtype=torch.bool)
                quota_mask.scatter_(1, indices, True)
                self._last_semantic_oracle_overlap = (
                    quota_mask.gather(1, oracle_indices).float().mean()
                )
                oracle_affinity = gate_values.gather(1, oracle_indices).sum(dim=1)
                quota_affinity = gate_values.gather(1, indices).sum(dim=1)
                self._last_semantic_affinity_regret = (
                    (oracle_affinity - quota_affinity)
                    / oracle_affinity.abs().clamp_min(1e-8)
                ).mean()
                lane_ids = indices.remainder(self.semantic_lanes)
                lane_mass = weights.new_zeros(
                    weights.shape[0], self.semantic_lanes
                )
                lane_mass.scatter_add_(1, lane_ids, weights)
                expected_mass = self.scaling_factor / float(self.semantic_lanes)
                self._last_semantic_lane_mass_max_error = (
                    lane_mass.sub(expected_mass).abs().max()
                )
                lane_count = torch.zeros_like(lane_mass)
                lane_count.scatter_add_(1, lane_ids, torch.ones_like(weights))
                expected_count = self.top_k / float(self.semantic_lanes)
                self._last_semantic_lane_count_max_error = (
                    lane_count.sub(expected_count).abs().max()
                )

        # Update load tracking (idempotent — overwrites, safe under grad checkpointing).
        if (self.training and (self._load_recording_enabled or self.router_avg_family)) or record_load:
            self._update_load_counts(indices, weights, x.shape[0])
            self._telemetry_fresh = False  # New load counts — telemetry needs refresh

        return indices, weights, logits

    def _hash_route(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        token_ids: torch.Tensor | None,
        record_load: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fixed selection: table lookup on the token id, learned mixing.

        ``indices`` come from ``hash_table[token_ids]`` (no argmax, no bias,
        no balancing); ``weights`` are the sigmoid of the selected logits,
        normalized over the selected set, times the scaling factor -- the
        same normalization the sigmoid path applies to its top-k.  When
        ``z_loss_coef`` > 0 the z-loss is computed over the SELECTED logits
        only (the mixer-collapse remedy in docs/ops/HASH_ROUTER.md).
        """
        assert self.hash_table is not None
        if token_ids is None:
            raise ValueError(
                "hash selection needs token_ids (MeshModel sets the per-forward "
                "token context; pass token_ids= when calling the router directly)"
            )
        ids = token_ids.reshape(-1)
        if ids.numel() != logits.shape[0]:
            raise ValueError(
                f"token_ids has {ids.numel()} ids for {logits.shape[0]} routed tokens"
            )
        table = self.hash_table
        if ids.device != table.device:
            ids = ids.to(table.device)
        indices = table.index_select(0, ids.long()).long()  # (n_tokens, top_k)
        if indices.device != logits.device:
            indices = indices.to(logits.device)
        _dump = _hash_routing_dump()
        if _dump is not None:
            # MESH_HASH_ROUTING_DUMP (docs/ops/HASH_ROUTER.md section 9): the
            # gate-3 evidence -- (id, selection) at a few positions of the
            # first microbatches.  Under a CUDA-graph capture it only
            # registers these tensors on the capturing stage (read after
            # each replay); inert once the quotas are spent.
            _dump.record(
                layer_index=self.hash_layer_index,
                token_ids=ids,
                indices=indices,
                table=table,
                checksum=self.hash_checksum,
                recompute=_hash_is_recompute(),
            )

        if logits.dtype != x.dtype:
            logits_score = logits
            logits = logits.to(x.dtype)
        else:
            logits_score = logits
        if getattr(self, "z_loss_coef", 0.0) > 0.0:
            selected_scores = logits_score.gather(1, indices).float()
            z2 = torch.logsumexp(selected_scores, dim=-1).square().mean()
            self.last_router_z_loss = z2.detach()
            self.last_router_z_penalty = (
                self.z_loss_coef * z2 if (self.training and torch.is_grad_enabled()) else None
            )

        gate_values = torch.sigmoid(logits)
        selected_gates = torch.gather(gate_values, 1, indices)
        gate_sum = selected_gates.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = (selected_gates / gate_sum) * self.scaling_factor

        with torch.no_grad():
            normalized_weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            self._last_logit_abs_mean = logits.detach().float().abs().mean()
            self._last_logit_abs_max = logits.detach().float().abs().max()
            self._last_sigmoid_saturation = (
                (selected_gates.detach() < 0.01) | (selected_gates.detach() > 0.99)
            ).float().mean()
            self._last_selected_weight_entropy = -(
                normalized_weights.detach().float()
                * normalized_weights.detach().float().clamp_min(1e-8).log()
            ).sum(dim=-1).mean()
            self._last_topk_margin = logits.new_tensor(float("nan"))

        if (self.training and (self._load_recording_enabled or self.router_avg_family)) or record_load:
            self._update_load_counts(indices, weights, x.shape[0])
            self._telemetry_fresh = False

        return indices, weights, logits

    def _update_load_counts(
        self,
        indices: torch.Tensor,
        weights: torch.Tensor,
        n_tokens: int,
    ) -> None:
        """Update membership load and selected gate-mass tracking buffers."""
        counts = torch.zeros(self.n_experts, device=indices.device, dtype=torch.float32)
        counts.scatter_add_(
            0,
            indices.reshape(-1),
            torch.ones(indices.numel(), device=indices.device, dtype=torch.float32),
        )
        if self.router_avg_family and self.training and torch.is_grad_enabled() and not _hash_is_recompute():
            self.router_avg_counts.add_(counts)
            self.router_avg_tokens.add_(n_tokens)
        # Keep the registered buffer's storage stable. Rebinding it to a
        # compiled CUDA-graph output makes the module retain graph-owned
        # storage that is overwritten on the next replay.
        self.expert_load_counts.copy_(counts).div_(max(n_tokens, 1))
        gate_mass = torch.zeros_like(counts)
        gate_mass.scatter_add_(
            0,
            indices.reshape(-1),
            weights.detach().reshape(-1).float(),
        )
        self.expert_gate_mass.copy_(gate_mass).div_(max(n_tokens, 1))

    @torch.no_grad()
    def update_telemetry(self) -> None:
        """Update routing entropy and per-expert activation frequency EMA.

        Idempotent within a step: multiple calls between forwards return cached
        results without advancing the EMA. The forward pass clears the freshness
        flag when new load counts are available.

        Must be called after at least one forward pass (uses expert_load_counts)."""
        if self._telemetry_fresh:
            return  # Already updated for current load counts

        # Routing entropy from post-top-k selection frequency.
        p = self.expert_load_counts / self.expert_load_counts.sum().clamp(min=1e-8)
        log_p = torch.log(p.clamp(min=1e-8))
        self.routing_entropy = -(p * log_p).sum()

        # Per-expert activation frequency EMA.
        if not self._ema_initialized:
            self.activation_freq_ema.copy_(self.expert_load_counts)
            self._ema_initialized = True
        else:
            self.activation_freq_ema.mul_(self._ema_decay).add_(
                self.expert_load_counts, alpha=1.0 - self._ema_decay
            )

        self._telemetry_fresh = True

    def adjust_bias(self, load_stats: torch.Tensor, lr: float = 0.01) -> None:
        """Adjust expert bias based on load statistics.

        Args:
            load_stats: (n_experts,) — fraction of tokens routed to each expert.
                        Balanced load sums to top_k (each token selects top_k experts).
            lr: Learning rate for bias adjustment.
        """
        if self.faa_owned:
            return
        if self.load_balancing != "adaptive_bias":
            raise RuntimeError("adjust_bias is disabled under quantile balancing")
        if self.selection_mode == "hash":
            # Inert: fixed selection never reads expert_bias.
            return
        fair_share = self.top_k / self.n_experts
        deviation = load_stats - fair_share
        # Increase bias for underloaded, decrease for overloaded.
        with torch.no_grad():
            self.expert_bias.sub_(lr * deviation)

    def detect_collapse(self, threshold: float = 0.05, min_consecutive: int = 3) -> torch.Tensor:
        """Detect experts that are consistently underutilized.

        An expert is flagged as collapsed only after being below the threshold
        for min_consecutive rounds, avoiding false alarms from transient load
        fluctuations.

        Args:
            threshold: Fraction of fair-share below which an expert is "underloaded".
            min_consecutive: Number of consecutive underloaded rounds before flagging.

        Returns:
            Boolean mask (n_experts,) — True for collapsed experts.
        """
        fair_share = self.top_k / self.n_experts
        underloaded = self.expert_load_counts < (threshold * fair_share)
        self.consecutive_underload = torch.where(
            underloaded,
            self.consecutive_underload + 1,
            torch.zeros_like(self.consecutive_underload),
        )
        return self.consecutive_underload >= min_consecutive
