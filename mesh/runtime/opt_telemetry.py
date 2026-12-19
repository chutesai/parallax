"""Cheap trainer optimizer telemetry (theta): clip-bound activity and AdamW state census.

Rank jsonl keys (``trunk/opt_*``):

* ``trunk/opt_clip_active_<lane>``  1.0 when that clip lane's pre-clip norm exceeded its bound on the latest step
* ``trunk/opt_clip_frac_<lane>``    fraction of steps (since process start) the lane's bound was active
* ``trunk/opt_clip_active_any`` / ``trunk/opt_clip_frac_any``   the same for "any lane clipped this step"
* ``trunk/opt_clip_steps``          steps observed

  Lanes are the partitions the trainer actually clips (``clip_firewalled_gradients``): ``global`` (the canonical
  fleet partition), ``local`` / ``synced`` (the firewalled partitions), ``trunk`` (single partition), ``index``,
  ``first_block_local`` / ``first_block_synced`` (the first-block lane, its own bound). Norms are compared BEFORE
  the first-block lane's fold, so each lane is judged against the bound that was applied to it. The comparison
  and the counters stay on the device (no host sync on the hot path); ``metrics()`` reads them once at log time.

  Emitted every ``every`` steps (the trainer passes ``--muon-telemetry-every``; 0 = never): the fractions are exact
  whenever emitted, the device counters are read once per emission.

* ``trunk/opt_adamw_*``  the AdamW half's state census over the in-place backend AND the fp32-master lanes
  (bitsandbytes 8-bit AdamW keeps small tensors in 32-bit state and allocates state lazily): tensors with 8-bit /
  32-bit / no state, the fraction of AdamW elements whose state is 8-bit, the state bytes, and whether any of the
  optimizers is bitsandbytes. Taken on the Muon telemetry cadence (and the first step).

* ``trunk/opt_muon_<family>_update_rms`` / ``_relative_update_rms`` / ``_momentum_quant_rel_err``  aliases of Muon's
  own telemetry (``mesh/optim/muon.py``: ``optimizer_muon_<family>_step_rms`` / ``_relative_step_rms`` /
  ``_momentum_quant_relative_rms``) on its cadence. The quantization error is int8-dequantized vs the momentum value
  being stored (bf16 on CUDA, fp32 on CPU): the error the int8 state adds, not an fp32-recomputation difference.
"""
from __future__ import annotations

from typing import Any

import torch

PREFIX = "trunk/opt_"


class ClipActivity:
    """Counts, per clip lane, the steps whose pre-clip norm exceeded the lane's bound."""

    def __init__(self, every: int = 1) -> None:
        self.every = int(every)
        self._device: torch.device | None = None
        self.steps = 0
        self._count: dict[str, torch.Tensor] = {}
        self._n: dict[str, int] = {}
        self._last: dict[str, torch.Tensor] = {}
        self._step_any: torch.Tensor | None = None
        self._any_count: torch.Tensor | None = None
        self._any_last: torch.Tensor | None = None

    @torch.no_grad()
    def observe(self, lane: str, norm: torch.Tensor, max_norm: float) -> None:
        """One lane's pre-clip norm this step (device tensor; never synced here)."""
        if self.every <= 0:
            return                                       # disabled: no device work at all
        active = (norm.detach().float() > float(max_norm)).float().reshape(())
        if self._device is None or (self._device.type == "cpu" and active.device.type != "cpu"):
            # pin the accelerator once one reports (the canonical helper's empty case is a CPU zero): the
            # counters then never force a host copy of a CUDA flag
            self._device = active.device
            self._migrate()
        active = active.to(self._device, non_blocking=True)
        prev = self._count.get(lane)
        self._count[lane] = active.clone() if prev is None else prev + active
        self._n[lane] = self._n.get(lane, 0) + 1
        self._last[lane] = active
        self._step_any = active if self._step_any is None else torch.maximum(self._step_any, active)

    def _migrate(self) -> None:
        dev = self._device
        self._count = {k: v.to(dev) for k, v in self._count.items()}
        self._last = {k: v.to(dev) for k, v in self._last.items()}
        for name in ("_step_any", "_any_count", "_any_last"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.to(dev))

    @torch.no_grad()
    def end_step(self) -> None:
        self.steps += 1
        if self._step_any is None:
            return
        self._any_last = self._step_any
        self._any_count = self._step_any.clone() if self._any_count is None else self._any_count + self._step_any
        self._step_any = None

    def metrics(self) -> dict[str, float]:
        if not self.steps or self.every <= 0 or self.steps % self.every:
            return {}
        out: dict[str, float] = {f"{PREFIX}clip_steps": float(self.steps)}
        lanes = sorted(self._count)
        tensors = [t for lane in lanes for t in (self._last[lane], self._count[lane])]
        if self._any_count is not None:
            tensors += [self._any_last, self._any_count]
        if not tensors:
            return out
        values = torch.stack([t.to(tensors[0].device) for t in tensors]).tolist()   # one host sync
        for i, lane in enumerate(lanes):
            out[f"{PREFIX}clip_active_{lane}"] = float(values[2 * i])
            out[f"{PREFIX}clip_frac_{lane}"] = float(values[2 * i + 1]) / max(1, self._n[lane])
        if self._any_count is not None:
            out[f"{PREFIX}clip_active_any"] = float(values[-2])
            out[f"{PREFIX}clip_frac_any"] = float(values[-1]) / self.steps
        return out


def _is_bnb(optimizer: Any) -> bool:
    return type(optimizer).__module__.split(".")[0] == "bitsandbytes"


def adamw_state_census(optimizers: Any, backend: str = "") -> dict[str, float]:
    """State presence of AdamW optimizers (torch or bitsandbytes 8-bit; one or a sequence): which tensors in their
    param groups carry 8-bit state (``state1`` uint8, bnb's layout), 32-bit state, or none yet (lazy / never
    stepped). Host-side walk over the param groups; no copies, no device sync."""
    if optimizers is None or not isinstance(optimizers, (list, tuple)):
        optimizers = [] if optimizers is None else [optimizers]
    optimizers = [o for o in optimizers if o is not None]
    bnb = backend == "bnb8bit" or any(_is_bnb(o) for o in optimizers)
    out: dict[str, float] = {f"{PREFIX}adamw_backend_bnb8bit": 1.0 if bnb else 0.0}
    if not optimizers:
        return out
    n8 = n32 = none = 0
    el8 = el_all = 0
    state_bytes = 0
    seen: set[int] = set()
    for optimizer in optimizers:
        _census_one(optimizer, seen, acc := [0, 0, 0, 0, 0, 0])
        n8, n32, none = n8 + acc[0], n32 + acc[1], none + acc[2]
        el8, el_all, state_bytes = el8 + acc[3], el_all + acc[4], state_bytes + acc[5]
    out.update({
        f"{PREFIX}adamw_8bit_tensors": float(n8),
        f"{PREFIX}adamw_32bit_tensors": float(n32),
        f"{PREFIX}adamw_nostate_tensors": float(none),
        f"{PREFIX}adamw_8bit_element_frac": (el8 / el_all) if el_all else 0.0,
        f"{PREFIX}adamw_state_bytes": float(state_bytes),
    })
    return out


def _census_one(optimizer: Any, seen: set[int], acc: list[int]) -> None:
    n8 = n32 = none = el8 = el_all = state_bytes = 0
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            if id(p) in seen:
                continue
            seen.add(id(p))
            numel = int(p.numel())
            el_all += numel
            st = optimizer.state.get(p) if hasattr(optimizer, "state") else None
            tensors = [v for v in (st or {}).values() if torch.is_tensor(v)]
            if not tensors:
                none += 1
                continue
            state_bytes += sum(int(t.numel()) * int(t.element_size()) for t in tensors)
            primary = (st or {}).get("state1", (st or {}).get("exp_avg"))
            if torch.is_tensor(primary) and primary.dtype == torch.uint8:
                n8 += 1
                el8 += numel
            else:
                n32 += 1
    acc[:] = [n8, n32, none, el8, el_all, state_bytes]


_MUON_ALIASES = (("_step_rms", "_update_rms"), ("_relative_step_rms", "_relative_update_rms"),
                 ("_momentum_quant_relative_rms", "_momentum_quant_rel_err"))


def muon_aliases(metrics: Any) -> dict[str, float]:
    """``trunk/opt_muon_<family>_*`` aliases of Muon's own per-family telemetry keys (present only on its cadence)."""
    out: dict[str, float] = {}
    for key, value in dict(metrics or {}).items():
        if not key.startswith("optimizer_muon_") or not isinstance(value, (int, float)):
            continue
        for suffix, alias in _MUON_ALIASES:
            if key.endswith(suffix) and not (suffix == "_step_rms" and key.endswith("_relative_step_rms")):
                family = key[len("optimizer_muon_"):-len(suffix)]
                out[f"{PREFIX}muon_{family}{alias}"] = float(value)
    return out
