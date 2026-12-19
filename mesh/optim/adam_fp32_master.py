"""fp32 master weights for the AdamW half of ``HybridMuonAdamW`` (WP K, 2026-09-13).

THE DEFECT (reports/p2_deepdive_20260913/norm_gains.md): the production model
is built under ``torch.set_default_dtype(torch.bfloat16)`` and every
Adam-scoped parameter (norm gains, residual controls, router gates, biases,
convs, the embedding, the output head) is stepped by ``bnb.optim.AdamW8bit``
writing the bf16 parameter IN PLACE. At |v| = 1.0 a bf16 change needs
|delta| >= 1.95e-3 (down) / 3.9e-3 (up); AdamW at lr 4.5e-4 produces ~4.5e-4
per step, the write-back rounds to the old value and the fp32 moments keep no
record of the lost update: the RMSNorm gains never moved from genesis in
600B+ tokens and ~62% of the embedding (|v| >= 0.5) is frozen. Muon matrices
(rms ~0.02) and the fp32 GDN2 controls are unaffected.

THE FIX (OFF by default; ``--adam-fp32-master`` / ``MESH_ADAM_FP32_MASTER=1``):
every Adam-scoped bf16/fp16 parameter gets an fp32 MASTER that the AdamW
backend steps; the bf16 parameter is the forward weight, rewritten as
``bf16(master)`` after every step. A compensation buffer around an in-place
bf16 kernel cannot work (the sub-ulp update is destroyed inside the kernel),
so the master is the only correct shape. Model dtypes, the fused / Triton
kernels (they keep reading the bf16 tensor), the trunk wire format, the
fragment coverage lists and the export census are untouched.

ACCOUNTING (norm_gains.md section 6). The master is the learner's PROGRESS
SOURCE, not a passive shadow: the trunk learner's capture snapshot and its
fold-on-install read the master (``TrunkLearner(progress_source=...)``), so
the window delta ``master - Pub`` carries sub-ulp progress into the packet /
EF in fp32. The masters are also install targets (``aliases``): the existing
install order (``_fold_progress`` banks every post-capture progress into EF
exactly once, THEN ``_install_foreach`` writes ``Pub_next``) re-anchors the
master to the installed value on every rank (followers through the node
fan-out's alias copies). Hydrates re-anchor without banking (work discarded
by design); under join quarantine the fold is dropped and the master follows
the installed value exactly like the forward weight (nothing computed under
quarantine is credited). Any other external writer (FAA replay, checkpoint
restore, hold-out restore) is caught by the per-step RESYNC: at every position
where ``param != bf16(master)`` the master is re-seeded from the parameter
(exactly, ``lerp`` with a 0/1 weight); elsewhere it keeps its sub-ulp carry.

THREE LANES, chosen by element count; the sealed launch env contract is
untouched (unset variables leave the live tree byte-identical):

* ``small``  (numel < ``MESH_ADAM_FP32_MASTER_SMALL_NUMEL``, default 4096 =
  bnb's ``min_8bit_size``): the ~390 norm gains / residual controls / biases /
  QB targets. bnb already keeps fp32 states for these, so the lane steps the
  masters with ``torch.optim.AdamW`` (fused on CUDA, foreach on CPU) and does
  every side operation (resync, grad staging, write-back, telemetry) with
  ``torch._foreach_*``: ~12 launches per step for the whole set, no per-tensor
  Python loop with launches inside, no device sync.
* ``blockwise`` (small_numel <= numel, not big): router gates, conv1d, index
  matrices. Masters are stepped by the configured backend (bnb AdamW8bit keeps
  its 8-bit blockwise states, now on an fp32 parameter); side operations are
  foreach-batched like ``small``. ``MESH_ADAM_FP32_MASTER_BLOCKWISE_BACKEND=
  torch`` moves the lane to fused torch AdamW (fp32 states, +8 B/element,
  avoids bnb 0.49's per-parameter ``torch.cuda.synchronize`` in ``step``).
* ``big``: ``embed.weight`` under ``MESH_ADAM_FP32_MASTER_EMBEDDING`` (``1`` =
  device-resident master, the default when the flag is on; ``cpu`` = host-
  resident master + torch fused AdamW on the host, the documented fallback
  for boxes without GPU headroom; ``0`` = no master, the tensor stays on the
  legacy in-place path and the census WARNS instead of refusing) and
  ``lm_head.weight`` under ``MESH_ADAM_FP32_MASTER_LM_HEAD`` (default ``0``:
  its values are < 0.25 and not rounding-limited today; ``1``/``cpu`` opt in).
  Any other tensor >= ``MESH_ADAM_FP32_MASTER_BIG_NUMEL`` (2^24) rides the big
  lane device-resident. Device masters are stepped in chunk views
  (``MESH_ADAM_FP32_MASTER_BIG_CHUNK`` elements, default 2^24, a multiple of
  bnb's 256-element block: bit-identical to an unchunked step) so the fp32
  gradient transient is one chunk, not the whole tensor.

PER-RANK MEMORY (production 8B shapes; norm_gains.md section 6 sizes): the
small + blockwise set is 5,236,386 elements -> 21 MB masters + 21 MB staged
fp32 gradients + 52 MB foreach scratch (bf16 rounded copy, fp32 mask, fp32
parameter copy) = ~94 MB device. ``embed.weight`` (147,898,368 elements):
+592 MB device master and one 64 MB chunk transient per step (device mode), or
+592 MB master + 1,183 MB fp32 Adam moments + 296 MB pinned staging on the
HOST (cpu mode, ~2.1 GB host RAM per rank and ~100-200 ms of training-thread
time per step for the D2H / host step / H2D round trip). ``lm_head.weight``
costs the same again when switched on. Local training checkpoints grow by the
master bytes (fp32, exact: the sub-ulp carry survives a resume). A memory
test with fp32 staging, optimizer buffers and the owner fold overlap ON is a
launch gate (docs/ops/ADAM_FP32_MASTER.md).
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

ENV_FLAG = "MESH_ADAM_FP32_MASTER"
ENV_EMBEDDING = "MESH_ADAM_FP32_MASTER_EMBEDDING"
ENV_LM_HEAD = "MESH_ADAM_FP32_MASTER_LM_HEAD"
ENV_SMALL_NUMEL = "MESH_ADAM_FP32_MASTER_SMALL_NUMEL"
ENV_BIG_NUMEL = "MESH_ADAM_FP32_MASTER_BIG_NUMEL"
ENV_BIG_CHUNK = "MESH_ADAM_FP32_MASTER_BIG_CHUNK"
ENV_BLOCKWISE_BACKEND = "MESH_ADAM_FP32_MASTER_BLOCKWISE_BACKEND"
ENV_TELEMETRY_EVERY = "MESH_ADAM_MASTER_TELEMETRY_EVERY"
ENV_TELEMETRY_SAMPLE = "MESH_ADAM_MASTER_TELEMETRY_SAMPLE"
ENV_CENSUS = "MESH_ADAM_MASTER_CENSUS"

STATE_FORMAT = "adam_fp32_master_v1"
LOW_PRECISION = (torch.bfloat16, torch.float16)
EMBEDDING_NAME = "embed.weight"
LM_HEAD_NAME = "lm_head.weight"
_BNB_BLOCK = 256  # bnb blockwise 8-bit state block; chunk sizes are multiples of it
_MODES = ("device", "cpu", "off")

FAMILIES: tuple[str, ...] = (
    "norm", "residual_control", "embedding", "lm_head", "router", "gdn2_scalar",
    "conv", "bias", "msa_index", "other",
)


def adam_family_of(name: str) -> str:
    """Telemetry / census family of an Adam-scoped parameter name."""
    padded = f".{name}."
    if name.startswith("mhc.") or name.startswith("block_attn_res"):
        return "residual_control"
    if name.endswith("norm.weight") or name.startswith("final_norm."):
        # layers.N.norm, final_norm, kv_latent_norm, _fast_impl.o_norm, g_norm
        return "norm"
    if name.startswith("embed."):
        return "embedding"
    if name.startswith("lm_head."):
        return "lm_head"
    if ".router." in padded:
        return "router"
    if any(f in padded for f in (".index_q_", ".index_k_", ".index_weights_", ".index_gate_", ".index_kv_")):
        return "msa_index"
    try:
        from mesh.runtime.gdn2_scalar_names import is_recurrent_dyn_scalar

        if is_recurrent_dyn_scalar(name):
            return "gdn2_scalar"
    except Exception:  # noqa: BLE001 - the classifier import is optional here
        pass
    if "conv1d" in name:
        return "conv"
    if name.endswith(".bias"):
        return "bias"
    return "other"


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc


def _env_flag(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = str(env.get(key, "") or "").strip().lower()
    if not raw:
        return bool(default)
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{key} must be 0/1, got {raw!r}")


def _env_mode(env: Mapping[str, str], key: str, default: str) -> str:
    raw = str(env.get(key, "") or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "on", "device", "gpu"}:
        return "device"
    if raw == "cpu":
        return "cpu"
    if raw in {"0", "false", "off"}:
        return "off"
    raise ValueError(f"{key} must be 1/device, cpu or 0/off, got {raw!r}")


@dataclass(frozen=True)
class AdamMasterPolicy:
    enabled: bool = False
    embedding_mode: str = "device"  # embed.weight: device | cpu | off
    lm_head_mode: str = "off"       # lm_head.weight: device | cpu | off
    small_numel: int = 4096
    big_numel: int = 1 << 24
    big_chunk: int = 1 << 24
    blockwise_backend: str = "backend"  # backend | torch
    telemetry_every: int = 8
    telemetry_sample: int = 65536
    census: bool = True

    def __post_init__(self) -> None:
        if self.embedding_mode not in _MODES:
            raise ValueError(f"{ENV_EMBEDDING} must be 1/device, cpu or 0/off")
        if self.lm_head_mode not in _MODES:
            raise ValueError(f"{ENV_LM_HEAD} must be 1/device, cpu or 0/off")
        if self.blockwise_backend not in {"backend", "torch"}:
            raise ValueError(f"{ENV_BLOCKWISE_BACKEND} must be backend or torch")
        if self.small_numel < 1 or self.big_numel < self.small_numel:
            raise ValueError("small_numel >= 1 and big_numel >= small_numel required")
        if self.big_chunk < _BNB_BLOCK or self.big_chunk % _BNB_BLOCK:
            raise ValueError(f"big_chunk must be a positive multiple of {_BNB_BLOCK}")
        if self.telemetry_every < 0 or self.telemetry_sample < 1:
            raise ValueError("telemetry_every >= 0 and telemetry_sample >= 1 required")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        enabled: bool | None = None,
        census: bool | None = None,
    ) -> "AdamMasterPolicy":
        env = os.environ if env is None else env
        on = _env_flag(env, ENV_FLAG, False) if enabled is None else bool(enabled)
        return cls(
            enabled=on,
            embedding_mode=_env_mode(env, ENV_EMBEDDING, "device"),
            lm_head_mode=_env_mode(env, ENV_LM_HEAD, "off"),
            small_numel=_env_int(env, ENV_SMALL_NUMEL, 4096),
            big_numel=_env_int(env, ENV_BIG_NUMEL, 1 << 24),
            big_chunk=_env_int(env, ENV_BIG_CHUNK, 1 << 24),
            blockwise_backend=str(env.get(ENV_BLOCKWISE_BACKEND, "backend") or "backend").strip().lower(),
            telemetry_every=_env_int(env, ENV_TELEMETRY_EVERY, 8),
            telemetry_sample=_env_int(env, ENV_TELEMETRY_SAMPLE, 65536),
            census=_env_flag(env, ENV_CENSUS, True) if census is None else bool(census),
        )

    def lane_for(self, name: str, numel: int) -> tuple[str, str]:
        """``(lane, mode)``: lane in small / blockwise / big, mode the big
        lane's residency (device / cpu / off; empty for the other lanes)."""
        if name == EMBEDDING_NAME:
            return "big", self.embedding_mode
        if name == LM_HEAD_NAME:
            return "big", self.lm_head_mode
        if numel >= self.big_numel:
            return "big", "device"
        if numel >= self.small_numel:
            return "blockwise", ""
        return "small", ""

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "embedding": self.embedding_mode, "lm_head": self.lm_head_mode,
            "small_numel": self.small_numel, "big_numel": self.big_numel,
            "big_chunk": self.big_chunk, "blockwise_backend": self.blockwise_backend,
            "telemetry_every": self.telemetry_every, "telemetry_sample": self.telemetry_sample,
        }


# ------------------------------------------------------------------ backends


def _make_torch_adamw(groups: list[dict[str, Any]], *, lr: float, device_type: str) -> torch.optim.Optimizer:
    """Fused on CUDA, foreach elsewhere (both batch across tensors)."""
    if device_type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=lr, fused=True)
        except (RuntimeError, ValueError):
            pass
    try:
        return torch.optim.AdamW(groups, lr=lr, foreach=True)
    except (RuntimeError, ValueError):
        return torch.optim.AdamW(groups, lr=lr)


def _make_backend_adamw(groups: list[dict[str, Any]], *, lr: float, backend: str, device_type: str):
    """The configured production backend (bnb AdamW8bit) or torch AdamW."""
    if backend == "bnb8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=lr), "bnb8bit"
    return _make_torch_adamw(groups, lr=lr, device_type=device_type), "torch"


def _mirror_group(parent: Mapping[str, Any], params: list[torch.Tensor], parent_index: int) -> dict[str, Any]:
    group = {k: v for k, v in parent.items() if k != "params"}
    group["params"] = params
    group["_mesh_parent_group_index"] = int(parent_index)
    return group


def _sync_group_hparams(optimizer: Any, parents: Sequence[Mapping[str, Any]]) -> None:
    for group in optimizer.param_groups:
        parent = parents[int(group["_mesh_parent_group_index"])]
        for key in ("lr", "weight_decay", "betas", "eps", "maximize"):
            if key in parent:
                group[key] = parent[key]


def _count(tensors: Sequence[torch.Tensor]) -> float:
    return float(sum(float(v) for v in torch._foreach_norm(tensors, 1))) if tensors else 0.0


# --------------------------------------------------------------- foreach lane


class _ForeachLane:
    """``small`` and ``blockwise``: masters on the parameters' device, every
    side operation batched with ``torch._foreach_*``."""

    def __init__(
        self,
        name: str,
        entries: list[tuple[int, str, nn.Parameter]],  # (parent group index, name, param)
        parents: Sequence[Mapping[str, Any]],
        *,
        lr: float,
        backend: str,
    ) -> None:
        self.name = name
        self.parents = parents
        self.params: list[nn.Parameter] = [p for _, _, p in entries]
        self.names: list[str] = [n for _, n, _ in entries]
        self.group_index: list[int] = [g for g, _, _ in entries]
        self.masters: list[torch.Tensor] = [p.detach().to(torch.float32).clone() for p in self.params]
        self.grads: list[torch.Tensor] = [torch.zeros_like(m) for m in self.masters]
        self.rounded: list[torch.Tensor] = [p.detach().clone() for p in self.params]  # == bf16(master)
        self.mask32: list[torch.Tensor] = [torch.empty_like(m) for m in self.masters]
        self.p32: list[torch.Tensor] = [torch.empty_like(m) for m in self.masters]
        self.numel = sum(int(m.numel()) for m in self.masters)
        self.optimizer: Any | None = None
        self.backend = backend
        if self.params:
            by_group: dict[int, list[torch.Tensor]] = {}
            for g, m in zip(self.group_index, self.masters):
                by_group.setdefault(g, []).append(m)
            groups = [_mirror_group(parents[g], ms, g) for g, ms in sorted(by_group.items())]
            self.optimizer, self.backend = _make_backend_adamw(
                groups, lr=lr, backend=backend, device_type=self.params[0].device.type
            )
        self.last_external_positions = 0.0
        self._moved: list[torch.Tensor] | None = None

    # -- per-step -------------------------------------------------------
    @torch.no_grad()
    def resync_from_params(self, *, count: bool) -> None:
        """Re-seed the master at every position an external writer changed."""
        if not self.params:
            return
        # Compare against bf16(master) recomputed NOW, not the buffer from the
        # last write-back: a writer that moved master and shadow together
        # (install alias, fragment re-warm) must not re-seed the master from
        # the rounded shadow (that would drop <= half an ulp per position);
        # only a shadow-only writer differs from bf16(master).
        torch._foreach_copy_(self.rounded, self.masters)
        diff = torch._foreach_sub(self.params, self.rounded)  # nonzero <=> shadow-only external write
        torch._foreach_abs_(diff)
        torch._foreach_sign_(diff)  # {0, 1}, exact
        torch._foreach_copy_(self.mask32, diff)
        torch._foreach_copy_(self.p32, self.params)
        torch._foreach_lerp_(self.masters, self.p32, self.mask32)  # weight 1 -> exactly p, 0 -> master
        torch._foreach_copy_(self.rounded, self.params)  # == bf16(master) everywhere again
        if count:
            self.last_external_positions = _count(diff)

    @torch.no_grad()
    def step(self, *, telemetry: bool) -> None:
        if not self.params:
            return
        _sync_group_hparams(self.optimizer, self.parents)
        present = [i for i, p in enumerate(self.params) if p.grad is not None]
        if len(present) == len(self.params):
            torch._foreach_copy_(self.grads, [p.grad for p in self.params])
            for m, g in zip(self.masters, self.grads):
                if m.grad is None:
                    m.grad = g
        else:
            for m in self.masters:
                m.grad = None
            if present:
                torch._foreach_copy_([self.grads[i] for i in present], [self.params[i].grad for i in present])
                for i in present:
                    self.masters[i].grad = self.grads[i]
        if present:
            self.optimizer.step()
        before = [r.clone() for r in self.rounded] if telemetry else None
        torch._foreach_copy_(self.rounded, self.masters)  # RNE fp32 -> bf16
        torch._foreach_copy_(self.params, self.rounded)
        if before is not None:
            moved = torch._foreach_sub(self.rounded, before)
            torch._foreach_abs_(moved)
            torch._foreach_sign_(moved)
            self._moved = moved

    # -- telemetry ------------------------------------------------------
    @torch.no_grad()
    def telemetry(self) -> dict[str, dict[str, float]]:
        """Per family: elements, positions moved this step, max |master - bf16|."""
        out: dict[str, dict[str, float]] = {}
        if not self.params:
            return out
        moved_counts = [float(v) for v in torch._foreach_norm(self._moved, 1)] if self._moved is not None else None
        torch._foreach_copy_(self.p32, self.rounded)  # rounded == param after the write-back
        drift = torch._foreach_sub(self.masters, self.p32)
        drift_max = [float(v) for v in torch._foreach_norm(drift, float("inf"))]
        for i, name in enumerate(self.names):
            fam = adam_family_of(name)
            row = out.setdefault(fam, {"elements": 0.0, "moved": 0.0, "drift_max": 0.0, "tensors": 0.0})
            row["elements"] += float(self.masters[i].numel())
            row["tensors"] += 1.0
            if moved_counts is not None:
                row["moved"] += moved_counts[i]
            row["drift_max"] = max(row["drift_max"], drift_max[i])
        self._moved = None
        return out

    # -- state ----------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "masters": [m.detach().cpu() for m in self.masters],
            "optimizer": None if self.optimizer is None else self.optimizer.state_dict(),
            "backend": self.backend,
        }

    def _relayout_optimizer_state(self, saved: Mapping[str, Any], saved_names: list[str]) -> dict[str, Any]:
        """The saved lane-optimizer state re-indexed into THIS lane's layout.

        The writer's flat order is its ``names`` order (masters in ascending
        parent-group order = the entries order). The outer optimizer groups
        may have been re-partitioned since (the 2026-09-14 family-disjoint
        layout, a resume under other family multipliers): moments follow the
        master by NAME, and the group dicts are the live mirror groups, so a
        stale ``_mesh_parent_group_index`` from the checkpoint can never point
        a master at another parent's weight decay (Review round-3 P1)."""
        groups = self.optimizer.param_groups
        live_flat = [m for g in groups for m in g["params"]]
        pos_of = {id(m): j for j, m in enumerate(live_flat)}
        name_of = {id(m): n for m, n in zip(self.masters, self.names)}
        saved_pos = {n: i for i, n in enumerate(saved_names)}
        saved_groups = list(saved.get("param_groups") or [])
        n_saved = sum(len(g.get("params", [])) for g in saved_groups)
        if n_saved != len(saved_names) or len(live_flat) != len(self.masters):
            raise ValueError(
                f"adam fp32 master lane {self.name}: checkpoint optimizer covers {n_saved} masters, "
                f"names {len(saved_names)}, live {len(live_flat)}"
            )
        saved_state = saved.get("state") or {}
        state: dict[int, Any] = {}
        for m in live_flat:
            i = saved_pos[name_of[id(m)]]
            entry = saved_state.get(i, saved_state.get(str(i)))
            if entry is not None:
                state[pos_of[id(m)]] = entry
        param_groups = []
        for g in groups:
            ng = {k: v for k, v in g.items() if k != "params"}
            ng["params"] = [pos_of[id(m)] for m in g["params"]]
            param_groups.append(ng)
        return {"state": state, "param_groups": param_groups}

    @torch.no_grad()
    def load_state_dict(self, payload: Mapping[str, Any]) -> int:
        """Returns the number of positions whose parameter disagrees with the
        restored master (a parameter restored from another source); they are
        re-seeded from the parameter by the next resync.

        The checkpoint's masters may be listed in another ORDER (the outer
        optimizer groups were re-partitioned since the write): the same set
        of names loads by name; a different set refuses."""
        saved_names = list(payload.get("names", []))
        if saved_names != self.names and (
            sorted(saved_names) != sorted(self.names) or len(set(saved_names)) != len(saved_names)
        ):
            raise ValueError(f"adam fp32 master lane {self.name}: parameter partition differs from checkpoint")
        if not self.params:
            return 0
        if payload.get("backend", self.backend) != self.backend:
            raise ValueError(
                f"adam fp32 master lane {self.name}: checkpoint backend {payload.get('backend')!r} "
                f"differs from {self.backend!r}"
            )
        saved_pos = {n: i for i, n in enumerate(saved_names)}
        saved_masters = payload["masters"]
        for m, name in zip(self.masters, self.names):
            saved = saved_masters[saved_pos[name]]
            if tuple(saved.shape) != tuple(m.shape):
                raise ValueError(f"adam fp32 master lane {self.name}: master shape mismatch")
            m.copy_(saved.to(device=m.device, dtype=torch.float32))
        if payload.get("optimizer") is not None:
            self.optimizer.load_state_dict(self._relayout_optimizer_state(payload["optimizer"], saved_names))
            _sync_group_hparams(self.optimizer, self.parents)
        torch._foreach_copy_(self.rounded, self.masters)
        mismatch = torch._foreach_sub(self.params, self.rounded)
        torch._foreach_abs_(mismatch)
        torch._foreach_sign_(mismatch)
        return int(_count(mismatch))

    def state_for(self, param: torch.Tensor):
        for p, m in zip(self.params, self.masters):
            if p is param:
                return self.optimizer.state, m
        raise KeyError(param)


# ------------------------------------------------------------------ big lane


class _BigMaster:
    """One big tensor (embedding / output head): fp32 master on the device or
    on the host, stepped in chunk views."""

    def __init__(
        self,
        group_index: int,
        name: str,
        param: nn.Parameter,
        parents: Sequence[Mapping[str, Any]],
        *,
        mode: str,
        policy: AdamMasterPolicy,
        lr: float,
        backend: str,
    ) -> None:
        if mode not in ("device", "cpu"):
            raise ValueError(f"big master {name}: mode must be device or cpu")
        self.name = name
        self.param = param
        self.parents = parents
        self.group_index = int(group_index)
        self.mode = mode
        self.chunk = int(policy.big_chunk)
        self.numel = int(param.numel())
        device = torch.device("cpu") if mode == "cpu" else param.device
        self.master = param.detach().to(device=device, dtype=torch.float32).clone().contiguous()
        flat = self.master.view(-1)
        self.chunks: list[torch.Tensor] = [flat[a : a + self.chunk] for a in range(0, self.numel, self.chunk)]
        self.staging: torch.Tensor | None = None
        if mode == "cpu":
            pin = param.device.type == "cuda"
            self.staging = torch.empty(self.numel, dtype=param.dtype, device="cpu", pin_memory=pin)
        group = _mirror_group(parents[self.group_index], list(self.chunks), self.group_index)
        if mode == "cpu":
            self.optimizer, self.backend = _make_torch_adamw([group], lr=lr, device_type="cpu"), "torch"
        else:
            self.optimizer, self.backend = _make_backend_adamw(
                [group], lr=lr, backend=backend, device_type=param.device.type
            )
        self._bnb_chunked = self.backend == "bnb8bit" and all(
            hasattr(self.optimizer, attr) for attr in ("init_state", "update_step", "prefetch_state", "initialized")
        )
        gen = torch.Generator(device="cpu").manual_seed(0x5EED ^ (self.numel & 0xFFFF))
        n_sample = min(int(policy.telemetry_sample), self.numel)
        self.sample_idx = torch.randperm(self.numel, generator=gen)[:n_sample].sort().values
        self._sample_idx_dev = self.sample_idx.to(param.device)
        self.last_external_positions = 0.0
        self._before_sample: torch.Tensor | None = None
        self._moved_count: float | None = None

    def _param_flat(self) -> torch.Tensor:
        return self.param.detach().view(-1)

    @torch.no_grad()
    def resync_from_params(self, *, count: bool) -> None:
        pf = self._param_flat()
        if self.mode == "cpu":
            assert self.staging is not None
            self.staging.copy_(pf)
            src = self.staging
        else:
            src = pf
        external = 0.0
        mflat = self.master.view(-1)
        for a in range(0, self.numel, self.chunk):
            b = min(a + self.chunk, self.numel)
            pv, mv = src[a:b], mflat[a:b]
            mask = pv.ne(mv.to(pv.dtype))
            mv.copy_(torch.where(mask, pv, mv))
            if count:
                external += float(mask.sum())
        self.last_external_positions = external

    @torch.no_grad()
    def _stage_grad_chunk(self, a: int, b: int) -> torch.Tensor:
        g = self.param.grad.detach().view(-1)[a:b]
        if self.mode == "cpu":
            return g.to(device="cpu", dtype=torch.float32)
        return g.to(torch.float32)

    @torch.no_grad()
    def step(self, *, telemetry: bool) -> None:
        if self.param.grad is None:
            return
        _sync_group_hparams(self.optimizer, self.parents)
        pf = self._param_flat()
        if telemetry:
            self._before_sample = pf[self._sample_idx_dev].clone()
        if self._bnb_chunked:
            opt = self.optimizer
            if not opt.initialized:
                opt.check_overrides()
                opt.to_gpu()
                opt.initialized = True
            group = opt.param_groups[0]
            for pindex, chunk in enumerate(self.chunks):
                a = pindex * self.chunk
                chunk.grad = self._stage_grad_chunk(a, a + int(chunk.numel()))
                if len(opt.state[chunk]) == 0:
                    opt.init_state(group, chunk, 0, pindex)
                opt.prefetch_state(chunk)
                opt.update_step(group, chunk, 0, pindex)
                chunk.grad = None
        else:
            for pindex, chunk in enumerate(self.chunks):
                a = pindex * self.chunk
                chunk.grad = self._stage_grad_chunk(a, a + int(chunk.numel()))
            self.optimizer.step()
            for chunk in self.chunks:
                chunk.grad = None
        if self.mode == "cpu":
            assert self.staging is not None
            self.staging.copy_(self.master.view(-1))  # RNE on the host
            pf.copy_(self.staging)
        else:
            pf.copy_(self.master.view(-1))
        if self._before_sample is not None:
            self._moved_count = float(pf[self._sample_idx_dev].ne(self._before_sample).sum())
            self._before_sample = None

    @torch.no_grad()
    def telemetry(self) -> dict[str, float]:
        cur = self._param_flat()[self._sample_idx_dev]
        if self.mode == "cpu":
            ms = self.master.view(-1)[self.sample_idx]
            cur = cur.to("cpu")
        else:
            ms = self.master.view(-1)[self._sample_idx_dev]
        drift = float((ms - cur.to(torch.float32)).abs().max()) if cur.numel() else 0.0
        row = {"elements": float(cur.numel()), "moved": float(self._moved_count or 0.0), "drift_max": drift, "tensors": 1.0}
        self._moved_count = None
        return row

    @torch.no_grad()
    def reset_state(self) -> int:
        """Whole-parameter optimizer reset (a hydrate): every chunk's moments
        and step clock, bnb's quantized states at their exact-zero code."""
        touched = 0
        for chunk in self.chunks:
            entry = self.optimizer.state.get(chunk)
            if not entry:
                continue
            for key, value in list(entry.items()):
                if str(key).startswith("qmap"):
                    continue
                if torch.is_tensor(value) and value.dtype == torch.uint8 and key in ("state1", "state2"):
                    codebook = entry.get("qmap" + key[-1])
                    if codebook is None:
                        raise RuntimeError(f"big master {self.name}: cannot reset quantized {key} without its codebook")
                    zero_code = int(codebook.abs().argmin().item())
                    if float(codebook[zero_code]) != 0.0:
                        raise RuntimeError(f"big master {self.name}: optimizer codebook has no exact zero")
                    value.fill_(zero_code)
                    touched += 1
                elif torch.is_tensor(value):
                    value.zero_()  # moments, absmax, a tensor step clock
                    touched += 1
                elif key == "step":
                    entry[key] = 0
        return touched

    def host_bytes(self) -> int:
        if self.mode != "cpu":
            return 0
        staging = 0 if self.staging is None else self.staging.numel() * self.staging.element_size()
        return self.numel * 4 + self.numel * 8 + staging  # master + fp32 moments + staging

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "chunk": self.chunk, "mode": self.mode, "backend": self.backend,
            "master": self.master.detach().cpu(), "optimizer": self.optimizer.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, payload: Mapping[str, Any]) -> int:
        if payload.get("name") != self.name:
            raise ValueError(f"adam fp32 big master: checkpoint names {payload.get('name')!r}, expected {self.name!r}")
        if int(payload.get("chunk", self.chunk)) != self.chunk:
            raise ValueError(
                f"adam fp32 big master {self.name}: chunk {payload.get('chunk')} differs from {self.chunk} "
                f"(set {ENV_BIG_CHUNK} to the checkpoint's value)"
            )
        if payload.get("backend", self.backend) != self.backend:
            raise ValueError(
                f"adam fp32 big master {self.name}: checkpoint backend {payload.get('backend')!r} "
                f"differs from {self.backend!r}"
            )
        saved = payload["master"]
        if tuple(saved.shape) != tuple(self.master.shape):
            raise ValueError(f"adam fp32 big master {self.name}: shape mismatch")
        self.master.copy_(saved.to(device=self.master.device, dtype=torch.float32))
        self.optimizer.load_state_dict(payload["optimizer"])
        # The parent index is THIS run's layout, never the writer's (the outer
        # groups may have been re-partitioned; Review round-3 P1): re-stamp and
        # re-mirror the hyperparameters before the first step.
        for group in self.optimizer.param_groups:
            group["_mesh_parent_group_index"] = self.group_index
        _sync_group_hparams(self.optimizer, self.parents)
        pf = self._param_flat()
        mismatch = 0
        for a in range(0, self.numel, self.chunk):
            b = min(a + self.chunk, self.numel)
            rounded = self.master.view(-1)[a:b].to(device=pf.device, dtype=pf.dtype)
            mismatch += int(pf[a:b].ne(rounded).sum())
        return mismatch


# ------------------------------------------------------------------- lanes


class AdamMasterLanes:
    """Every Adam-scoped low-precision parameter of a ``HybridMuonAdamW`` with
    its fp32 master, grouped into the three lanes."""

    def __init__(
        self,
        adam_groups: Sequence[Mapping[str, Any]],
        parents: Sequence[Mapping[str, Any]],
        *,
        policy: AdamMasterPolicy,
        names: Mapping[int, str],
        lr: float,
        backend: str,
    ) -> None:
        if not policy.enabled:
            raise ValueError("AdamMasterLanes requires an enabled policy")
        self.policy = policy
        self.parents = parents
        self.backend = backend
        small: list[tuple[int, str, nn.Parameter]] = []
        blockwise: list[tuple[int, str, nn.Parameter]] = []
        big: list[tuple[int, str, str, nn.Parameter]] = []
        self.switched_off: dict[str, str] = {}   # name -> the env switch that left it on the in-place path
        self.uncovered_fp32: list[str] = []
        for group in adam_groups:
            g = int(group["_mesh_parent_group_index"])
            for p in group["params"]:
                name = names.get(id(p))
                if name is None:
                    raise ValueError("adam fp32 master: every Adam-scoped parameter needs a name (pass parameter_names)")
                if p.dtype not in LOW_PRECISION:
                    self.uncovered_fp32.append(name)
                    continue
                lane, mode = policy.lane_for(name, int(p.numel()))
                if lane == "big":
                    if mode == "off":
                        self.switched_off[name] = ENV_EMBEDDING if name == EMBEDDING_NAME else ENV_LM_HEAD
                    else:
                        big.append((g, name, mode, p))
                elif lane == "blockwise":
                    blockwise.append((g, name, p))
                else:
                    small.append((g, name, p))
        self.small = _ForeachLane("small", small, parents, lr=lr, backend="torch")
        bw_backend = "torch" if policy.blockwise_backend == "torch" else backend
        self.blockwise = _ForeachLane("blockwise", blockwise, parents, lr=lr, backend=bw_backend)
        self.big: list[_BigMaster] = [
            _BigMaster(g, n, p, parents, mode=m, policy=policy, lr=lr, backend=backend) for g, n, m, p in big
        ]
        self._by_id: dict[int, tuple[str, torch.Tensor]] = {}
        for lane in (self.small, self.blockwise):
            for p, m in zip(lane.params, lane.masters):
                self._by_id[id(p)] = (lane.name, m)
        for item in self.big:
            self._by_id[id(item.param)] = (f"big:{item.mode}", item.master)
        self.steps = 0
        self.last_telemetry: dict[str, float] = {}
        self.last_step_ms = 0.0
        self.last_resync_ms = 0.0

    # -- membership ---------------------------------------------------------
    @property
    def parameter_ids(self) -> frozenset[int]:
        return frozenset(self._by_id)

    def master_of(self, param: torch.Tensor) -> torch.Tensor | None:
        entry = self._by_id.get(id(param))
        return None if entry is None else entry[1]

    def lane_of(self, param: torch.Tensor) -> str | None:
        entry = self._by_id.get(id(param))
        return None if entry is None else entry[0]

    def aliases_by_name(self) -> dict[str, torch.Tensor]:
        """``name -> master`` (the parameter's shape). Hand the SAME map to the
        trunk learner as ``progress_source`` (captures and folds read it) and
        as an install alias (installs re-anchor it) and to the node fan-out
        (followers re-anchor theirs from the broadcast primary)."""
        out: dict[str, torch.Tensor] = {}
        for lane in (self.small, self.blockwise):
            out.update(zip(lane.names, lane.masters))
        for item in self.big:
            out[item.name] = item.master
        return out

    def reset_big_state(self, param: torch.Tensor) -> int:
        for item in self.big:
            if item.param is param:
                return item.reset_state()
        return 0

    def memory_bytes(self) -> dict[str, int]:
        masters = sum(lane.numel * 4 for lane in (self.small, self.blockwise))
        staged_grads = masters
        scratch = sum(lane.numel * 10 for lane in (self.small, self.blockwise))  # rounded 2 + mask 4 + p32 4
        device_big = sum(item.numel * 4 for item in self.big if item.mode == "device")
        host = sum(item.host_bytes() for item in self.big)
        return {
            "device_masters": int(masters + device_big), "device_staged_grads": int(staged_grads),
            "device_scratch": int(scratch), "device_total": int(masters + staged_grads + scratch + device_big),
            "host_total": int(host),
        }

    # -- per-step -----------------------------------------------------------
    def _telemetry_step(self) -> bool:
        every = int(self.policy.telemetry_every)
        return every > 0 and (self.steps % every) == 0

    @torch.no_grad()
    def resync_from_params(self) -> None:
        t0 = time.perf_counter()
        count = self._telemetry_step()
        self.small.resync_from_params(count=count)
        self.blockwise.resync_from_params(count=count)
        for item in self.big:
            item.resync_from_params(count=count)
        self.last_resync_ms = (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def step(self) -> None:
        t0 = time.perf_counter()
        telemetry = self._telemetry_step()
        self.small.step(telemetry=telemetry)
        self.blockwise.step(telemetry=telemetry)
        for item in self.big:
            item.step(telemetry=telemetry)
        self.last_telemetry = self._collect_telemetry() if telemetry else {}
        self.steps += 1
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0

    def _collect_telemetry(self) -> dict[str, float]:
        rows: dict[str, dict[str, float]] = {}

        def merge(fam: str, row: Mapping[str, float]) -> None:
            dst = rows.setdefault(fam, {"elements": 0.0, "moved": 0.0, "drift_max": 0.0, "tensors": 0.0})
            dst["elements"] += row["elements"]
            dst["moved"] += row["moved"]
            dst["tensors"] += row["tensors"]
            dst["drift_max"] = max(dst["drift_max"], row["drift_max"])

        for lane in (self.small, self.blockwise):
            for fam, row in lane.telemetry().items():
                merge(fam, row)
        for item in self.big:
            merge(adam_family_of(item.name), item.telemetry())
        out: dict[str, float] = {}
        for fam, row in rows.items():
            out[f"adam/{fam}/moved_frac"] = row["moved"] / max(row["elements"], 1.0)
            out[f"adam/{fam}/master_drift_max"] = row["drift_max"]
            out[f"adam/{fam}/tensors"] = row["tensors"]
        external = (
            self.small.last_external_positions + self.blockwise.last_external_positions
            + sum(item.last_external_positions for item in self.big)
        )
        total = self.small.numel + self.blockwise.numel + sum(item.numel for item in self.big)
        out["adam/master_resync_frac"] = external / max(total, 1)
        out["adam/master_telemetry_every"] = float(self.policy.telemetry_every)
        return out

    def metrics(self) -> dict[str, float]:
        out = dict(self.last_telemetry)
        out["optimizer_adam_master_step_ms"] = self.last_step_ms
        out["optimizer_adam_master_resync_ms"] = self.last_resync_ms
        return out

    # -- state --------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "format": STATE_FORMAT,
            "policy": self.policy.summary(),
            "small": self.small.state_dict(),
            "blockwise": self.blockwise.state_dict(),
            "big": [item.state_dict() for item in self.big],
            "steps": int(self.steps),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> dict[str, int]:
        if payload.get("format") != STATE_FORMAT:
            raise ValueError(f"adam fp32 master payload format {payload.get('format')!r}, expected {STATE_FORMAT!r}")
        mismatches = {
            "small": self.small.load_state_dict(payload["small"]),
            "blockwise": self.blockwise.load_state_dict(payload["blockwise"]),
        }
        saved_big = list(payload.get("big", []))
        if [s.get("name") for s in saved_big] != [item.name for item in self.big]:
            raise ValueError("adam fp32 master: big-lane partition differs from checkpoint")
        for item, saved in zip(self.big, saved_big):
            mismatches[f"big:{item.name}"] = item.load_state_dict(saved)
        self.steps = int(payload.get("steps", 0))
        return mismatches

    @torch.no_grad()
    def reseed_from_params(self) -> None:
        """Masters := parameters (fresh optimizer on restored weights: the
        export-init / pack-boot / stage-seam paths)."""
        for lane in (self.small, self.blockwise):
            if lane.params:
                torch._foreach_copy_(lane.masters, lane.params)
                torch._foreach_copy_(lane.rounded, lane.params)
        for item in self.big:
            item.master.view(-1).copy_(item.param.detach().view(-1))


def master_alias_for(
    learner_params: Mapping[str, torch.Tensor], masters: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The trunk learner's master alias / progress source: every name of the
    FULL learner map (trunk tensors AND the avg-lane extras) that has a
    master. Partial by design (Muon-owned tensors have none); an fp32 tensor
    of the parameter's shape is required for every covered name."""
    out: dict[str, torch.Tensor] = {}
    for name, param in learner_params.items():
        master = masters.get(name)
        if master is None:
            continue
        if tuple(master.shape) != tuple(param.shape) or master.dtype != torch.float32:
            raise ValueError(
                f"fp32 master alias {name!r} must be an fp32 tensor of the parameter's shape "
                f"(got {master.dtype} {tuple(master.shape)} vs {tuple(param.shape)})"
            )
        out[name] = master
    return out


# ------------------------------------------------------------------- census


@dataclass
class CensusRow:
    name: str
    family: str
    dtype: str
    numel: int
    frac_ge_half: float
    frac_ge_one: float
    master: str | None  # lane label or None
    master_bytes: int
    refusal: str | None = None
    warning: str | None = None


@dataclass
class AdamMasterCensus:
    flag_on: bool
    rows: list[CensusRow]
    policy: dict[str, Any] = field(default_factory=dict)

    @property
    def refusals(self) -> list[CensusRow]:
        return [r for r in self.rows if r.refusal]

    @property
    def warnings(self) -> list[CensusRow]:
        return [r for r in self.rows if r.warning]

    def families(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for r in self.rows:
            f = out.setdefault(r.family, {"tensors": 0, "elements": 0, "ge_half": 0.0, "ge_one": 0.0, "mastered": 0, "master_bytes": 0})
            f["tensors"] += 1
            f["elements"] += r.numel
            f["ge_half"] += r.frac_ge_half * r.numel
            f["ge_one"] += r.frac_ge_one * r.numel
            f["mastered"] += r.numel if r.master else 0
            f["master_bytes"] += r.master_bytes
        for f in out.values():
            n = max(int(f["elements"]), 1)
            f["frac_ge_half"] = f.pop("ge_half") / n
            f["frac_ge_one"] = f.pop("ge_one") / n
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "flag_on": self.flag_on,
            "policy": self.policy,
            "families": self.families(),
            "rows": [r.__dict__ for r in self.rows],
            "refusals": [r.name for r in self.refusals],
            "warnings": [r.name for r in self.warnings],
        }

    def format_report(self, *, max_rows: int = 24) -> str:
        head = "adam-fp32-master census" + (" (flag ON)" if self.flag_on else " (flag OFF: warning only)")
        lines = [head]
        fams = self.families()
        lines.append("  family            tensors     elements   |v|>=0.5   |v|>=1.0   mastered   master_MB")
        for fam in sorted(fams, key=lambda k: -fams[k]["elements"]):
            f = fams[fam]
            lines.append(
                f"  {fam:<16} {int(f['tensors']):>8} {int(f['elements']):>12} "
                f"{f['frac_ge_half']:>9.4f} {f['frac_ge_one']:>9.4f} "
                f"{(f['mastered'] / max(f['elements'], 1)):>9.3f} {f['master_bytes'] / 1e6:>10.1f}"
            )
        frozen = sorted(
            (r for r in self.rows if r.master is None and r.frac_ge_half > 0.0),
            key=lambda r: -(r.frac_ge_half * r.numel),
        )
        if frozen:
            lines.append(
                f"  tensors WITHOUT a master holding |v| >= 0.5 (bf16 in-place AdamW at lr 4.5e-4 cannot move them): {len(frozen)}"
            )
            for r in frozen[:max_rows]:
                lines.append(
                    f"    {r.name:<52} {r.dtype:<14} numel={r.numel:<11} |v|>=0.5: {r.frac_ge_half:.4f}  |v|>=1.0: {r.frac_ge_one:.4f}"
                )
            if len(frozen) > max_rows:
                lines.append(f"    ... {len(frozen) - max_rows} more")
        for r in self.warnings:
            lines.append(f"  WARNING {r.name}: {r.warning}")
        if self.flag_on and any(r.name == LM_HEAD_NAME and r.master is None for r in self.rows):
            lines.append(
                f"  WARNING: {LM_HEAD_NAME} has NO fp32 master ({ENV_LM_HEAD} unset/0): its values are < 0.25 "
                "today and not rounding-limited; set it to 1 (+592 MB per rank) if the census above shows |v| >= 0.5"
            )
        for r in self.refusals:
            lines.append(f"  REFUSE  {r.name}: {r.refusal}")
        return "\n".join(lines)


@torch.no_grad()
def _magnitude_fracs(param: torch.Tensor) -> tuple[float, float]:
    n = int(param.numel())
    if n == 0:
        return 0.0, 0.0
    absval = param.detach().abs()
    return int((absval >= 0.5).sum()) / n, int((absval >= 1.0).sum()) / n


def census_adam_parameters(
    named_adam_params: Iterable[tuple[str, torch.Tensor]],
    *,
    flag_on: bool,
    lanes: AdamMasterLanes | None,
    policy: AdamMasterPolicy | None = None,
) -> AdamMasterCensus:
    """Per Adam-scoped parameter: dtype, |v| distribution, master coverage.

    Flag ON: every low-precision Adam-scoped parameter without a master is a
    REFUSAL, except the big-lane tensors an explicit switch
    (``MESH_ADAM_FP32_MASTER_EMBEDDING=0`` / ``MESH_ADAM_FP32_MASTER_LM_HEAD``
    unset) left on the in-place path: those WARN with their frozen share.
    Flag OFF: warnings only (the live tree's behaviour is unchanged).
    """
    rows: list[CensusRow] = []
    switched_off = dict(lanes.switched_off) if lanes is not None else {}
    for name, p in named_adam_params:
        lane = lanes.lane_of(p) if lanes is not None else None
        frac_half, frac_one = _magnitude_fracs(p)
        low = p.dtype in LOW_PRECISION
        row = CensusRow(
            name=name, family=adam_family_of(name), dtype=str(p.dtype), numel=int(p.numel()),
            frac_ge_half=frac_half, frac_ge_one=frac_one, master=lane,
            master_bytes=int(p.numel()) * 4 if lane else 0,
        )
        if low and lane is None:
            if flag_on and name in switched_off:
                row.warning = (
                    f"{switched_off[name]} leaves this {p.dtype} tensor on the in-place path: "
                    f"{frac_half:.1%} of its elements (|v| >= 0.5) cannot move at lr 4.5e-4"
                )
            elif flag_on:
                row.refusal = f"{p.dtype} Adam-scoped parameter has no fp32 master"
            elif frac_half > 0.0:
                row.warning = (
                    f"{p.dtype} in-place AdamW: {frac_half:.1%} of elements at |v| >= 0.5 are frozen "
                    f"at lr 4.5e-4 (enable {ENV_FLAG}=1)"
                )
        rows.append(row)
    return AdamMasterCensus(flag_on=bool(flag_on), rows=rows, policy=policy.summary() if policy else {})


def write_census_json(census: AdamMasterCensus, path: str | os.PathLike[str]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(census.to_json(), fh, indent=1, sort_keys=True)
