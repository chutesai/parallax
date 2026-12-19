"""Static per-device GPU memory budget (b129 zeta rented OOM root cause).

Root cause (``rca_oom/ROOT_CAUSE.md``): failed cohort installs kept ~0.9 GB
of GPU tensors alive through exception reference cycles (fixed at the source
in ``async_expert_state`` / ``apply_prepared_many``). Each such peak grew the
caching allocator's non-graph pool, which never returns segments, until a
consumer that needs memory OUTSIDE the allocator (a lazily loaded CUDA module
on the step-1000 ``collect_routing_metrics`` path, cuBLAS/NCCL workspaces)
found 23-800 MiB free and died with a raw ``CUDA error: out of memory``.

This module replaces a rate-limited ``torch.cuda.empty_cache()`` guard (it
trimmed ``reserved`` after the fact, synchronized the device, and protected
nothing between firings) with a STATIC budget that is checked once and then
enforced by the allocator itself:

1. Lane provisioning, computed once at startup (``configure_lane``):
   ``per_key_bytes`` is the shape-derived size of one prepared expert state
   (``FederatedReLoRAAsyncBridge.prepared_state_bytes_bound``: a dry
   ``prepare_ternary_rows`` of a zero row -- the same code that allocates the
   real rows -- plus the retained decoded codes and carry). The lane holds at
   most ``slots`` prepared states (the receiver's fixed semaphore), and one
   cohort install needs at most ``max_cohort x per_key_bytes`` more (the
   merged ``torch.cat`` copy; its members already hold lane slots). There is
   no owner-adoption reserve (b131): the adopter's vote is a sanity floor
   (``adoption_headroom``), and an adopter that later OOMs is a dead owner
   that the normal failover replaces.
2. ONE check, ``warm_steps`` steps after graph capture settles (or after the
   first steps when nothing is captured), re-verified with the same rule
   when a later capture allocates a new pool: ``cudaMemGetInfo`` free must cover
   ``slots_bytes + merge_headroom + driver_reserve + margin``; otherwise
   ``CudaBudgetUnderprovisioned`` is raised (fail loud: this configuration
   will OOM). Then ``torch.cuda.set_per_process_memory_fraction`` is set ONCE
   so the allocator's reserved bytes stay below ``reserved + free -
   driver_reserve``: past that the allocator returns its own idle cached
   segments (its built-in release-and-retry) instead of taking the driver's
   reserve. The fraction is lifted only while a graph capture/eviction runs
   (a capture cannot release cached blocks) and the SAME value is restored
   after it -- the invariant is re-verified, the cap is never recalibrated.
3. Telemetry, sampled ONLY every ``log_every`` steps (MFU: no allocator or
   driver query on other steps; rows carry the last sample): allocated /
   reserved / real free / cap, the allocator's ``num_alloc_retries`` and
   ``num_ooms`` (retries must stay 0 in steady state), and the process
   failed-cohort count, as row fields and a per-rank log line. Nothing reads
   them for control.

Env knobs (read once at trainer init; an invalid value fails loud):

* ``MESH_CUDA_BUDGET`` = ``1`` (default) | ``0``
* ``MESH_CUDA_BUDGET_ENFORCE`` = ``1`` (default) | ``0``: set the fraction
* ``MESH_CUDA_BUDGET_DRIVER_RESERVE_MB`` (768)
* ``MESH_CUDA_BUDGET_MARGIN_MB`` (512): allocator transients of periodic paths
  (eval, save, routing metrics) that the warm window may not have exercised
* ``MESH_CUDA_BUDGET_WARM_STEPS`` (8)
* ``MESH_CUDA_BUDGET_LOG_EVERY`` (50)
* ``MESH_CUDA_BUDGET_ADOPTION_FLOOR_MB`` (64): the adopter's vote refuses only
  below this much device free + reusable allocator cache
* ``MESH_CUDA_BUDGET_UNDERPROVISIONED`` = ``fail`` (default) | ``warn``
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Mapping

_MB = 1_000_000.0  # matches cuda_mem_*_mb (bytes / 1e6)
_MIB = 1 << 20

ENV_ENABLED = "MESH_CUDA_BUDGET"
ENV_ENFORCE = "MESH_CUDA_BUDGET_ENFORCE"
ENV_DRIVER_RESERVE = "MESH_CUDA_BUDGET_DRIVER_RESERVE_MB"
ENV_MARGIN = "MESH_CUDA_BUDGET_MARGIN_MB"
ENV_WARM_STEPS = "MESH_CUDA_BUDGET_WARM_STEPS"
ENV_LOG_EVERY = "MESH_CUDA_BUDGET_LOG_EVERY"
ENV_ADOPTION_FLOOR = "MESH_CUDA_BUDGET_ADOPTION_FLOOR_MB"
ENV_UNDERPROVISIONED = "MESH_CUDA_BUDGET_UNDERPROVISIONED"

ENV_KNOBS = (
    ENV_ENABLED,
    ENV_ENFORCE,
    ENV_DRIVER_RESERVE,
    ENV_MARGIN,
    ENV_WARM_STEPS,
    ENV_LOG_EVERY,
    ENV_ADOPTION_FLOOR,
    ENV_UNDERPROVISIONED,
)


class CudaBudgetFatal(RuntimeError):
    """A budget condition the trainer must not run past (``fatal`` so no
    install/poll handler absorbs it)."""

    fatal = True


class CudaBudgetUnderprovisioned(CudaBudgetFatal):
    """The startup check found that the device cannot hold the lane's fixed
    provisioning beside the driver reserve: this configuration will OOM."""


class CudaBudgetCapFailed(CudaBudgetFatal):
    """Installing the allocator cap failed while enforcement is on."""


@dataclass(frozen=True)
class CudaMemoryBudgetConfig:
    enabled: bool = True
    enforce: bool = True
    driver_reserve_mb: int = 768
    margin_mb: int = 512
    warm_steps: int = 8
    log_every: int = 50
    adoption_floor_mb: int = 64
    # "fail" (default): an underprovisioned check raises. "warn": alarm and
    # keep training; the cap then never goes below what is reserved now.
    underprovisioned: str = "fail"

    def __post_init__(self) -> None:
        if self.underprovisioned not in ("fail", "warn"):
            raise ValueError(f"{ENV_UNDERPROVISIONED} must be fail or warn, got {self.underprovisioned!r}")
        for name in ("driver_reserve_mb", "margin_mb", "adoption_floor_mb"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if int(self.warm_steps) < 1:
            raise ValueError(f"{ENV_WARM_STEPS} must be >= 1, got {self.warm_steps!r}")
        if int(self.log_every) < 0:
            raise ValueError(f"{ENV_LOG_EVERY} must be >= 0, got {self.log_every!r}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "CudaMemoryBudgetConfig":
        env = os.environ if env is None else env

        def _get(key: str, default: str) -> str:
            value = env.get(key)
            return default if value is None or str(value).strip() == "" else str(value).strip()

        def _flag(key: str) -> bool:
            raw = _get(key, "1")
            if raw not in ("0", "1"):
                raise ValueError(f"{key} must be 0 or 1, got {raw!r}")
            return raw == "1"

        return cls(
            enabled=_flag(ENV_ENABLED),
            enforce=_flag(ENV_ENFORCE),
            driver_reserve_mb=int(_get(ENV_DRIVER_RESERVE, "768")),
            margin_mb=int(_get(ENV_MARGIN, "512")),
            warm_steps=int(_get(ENV_WARM_STEPS, "8")),
            log_every=int(_get(ENV_LOG_EVERY, "50")),
            adoption_floor_mb=int(_get(ENV_ADOPTION_FLOOR, "64")),
            underprovisioned=_get(ENV_UNDERPROVISIONED, "fail"),
        )


class _TorchBackend:
    """The CUDA calls the budget uses, bound to one device."""

    def __init__(self, device) -> None:
        import torch

        self._torch = torch
        index = getattr(device, "index", None)
        if index is None:
            # set_per_process_memory_fraction needs an explicit index
            index = torch.cuda.current_device()
        self._device = torch.device("cuda", int(index))
        self.total = int(torch.cuda.get_device_properties(self._device).total_memory)

    def mem_get_info(self) -> tuple[int, int]:
        free, total = self._torch.cuda.mem_get_info(self._device)
        return int(free), int(total)

    def reserved(self) -> int:
        return int(self._torch.cuda.memory_reserved(self._device))

    def allocated(self) -> int:
        return int(self._torch.cuda.memory_allocated(self._device))

    def set_fraction(self, fraction: float) -> None:
        self._torch.cuda.set_per_process_memory_fraction(float(fraction), self._device)

    def memory_stats(self) -> dict:
        return dict(self._torch.cuda.memory_stats(self._device))

    def reusable_cache_bytes(self) -> int:
        """Cached-but-inactive bytes of THIS device's default allocator pool
        (segment_pool_id (0, 0)): a later PyTorch allocation can reuse them
        without new device memory. CUDA-graph private pools (any other pool id)
        are excluded -- their idle blocks serve only their own graph. A segment
        without a pool id gets no credit."""
        memory = self._torch.cuda.memory
        try:
            segments = memory.memory_snapshot(include_traces=False)
        except TypeError:   # an older signature without include_traces
            segments = memory.memory_snapshot()
        index = int(self._device.index)
        reusable = 0
        for segment in segments:
            if int(segment.get("device", -1)) != index:
                continue
            if tuple(segment.get("segment_pool_id") or ()) != (0, 0):
                continue
            reusable += max(0, int(segment["total_size"]) - int(segment["active_size"]))
        return reusable


class CudaMemoryBudget:
    """Per-rank static budget (see module docstring). ``backend`` is
    injectable for GPU-free tests; with none the budget binds ``torch.cuda``
    for ``device`` and is inactive unless it is an available CUDA device."""

    def __init__(
        self,
        config: CudaMemoryBudgetConfig,
        *,
        device: object = None,
        rank: int = 0,
        backend: object | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self._rank = int(rank)
        self._log = log if log is not None else (lambda line: print(line, flush=True))
        self._backend = backend
        if backend is None and config.enabled and getattr(device, "type", None) == "cuda":
            import torch

            if torch.cuda.is_available():
                self._backend = _TorchBackend(device)
        self.active = bool(config.enabled) and self._backend is not None
        self.total = int(getattr(self._backend, "total", 0) or 0) if self.active else 0
        self.per_key_bytes = 0
        self.learner = False
        self.slots = 0
        self.max_cohort = 0
        self.slots_bytes = 0
        self.merge_headroom = 0
        self.checked = False
        self.fraction = 1.0
        self.cap_bytes = 0
        self._capturing = False
        self.underprovisioned_events = 0
        self._resident_bytes: Callable[[], int] | None = None
        self._check_at_step: int | None = None
        self._last_log_step: int | None = None
        self._last_metrics: dict[str, float] | None = None

    # --- startup ---------------------------------------------------------------

    def configure_lane(
        self,
        *,
        per_key_bytes: int,
        slots: int,
        max_cohort: int,
        resident_bytes: Callable[[], int] | None = None,
        learner: bool = False,
    ) -> None:
        """Fixed lane provisioning, once at startup (see module docstring).
        ``resident_bytes`` reports the CUDA bytes the lane's ready states
        demonstrably hold at a check: they are part of the provisioning
        already, not missing from ``free`` (capped at the slots' bytes)."""
        self._resident_bytes = resident_bytes
        # role only (logged): adoption is NOT provisioned here (b131 -- the
        # adopter's vote is a sanity floor, see adoption_headroom)
        self.learner = bool(learner)
        self.per_key_bytes = max(0, int(per_key_bytes))
        self.slots = max(0, int(slots))
        self.max_cohort = max(0, int(max_cohort))
        self.slots_bytes = self.slots * self.per_key_bytes
        # the members are already allocated (they hold lane slots); the
        # install adds only the merged torch.cat copy: 1 x the cohort
        self.merge_headroom = self.max_cohort * self.per_key_bytes

    def required_free_bytes(self) -> int:
        return (
            self.slots_bytes
            + self.merge_headroom
            + (int(self.config.driver_reserve_mb) + int(self.config.margin_mb)) * _MIB
        )

    # --- capture brackets --------------------------------------------------------

    def note_capture_begin(self) -> None:
        """A graph capture/eviction starts: a capture cannot release cached
        blocks, so it never runs under the allocator cap."""
        if not self.active:
            return
        self._capturing = True
        if self.checked and self.config.enforce and self.fraction < 1.0:
            self._set_fraction(1.0, "lifting the cap for a capture")

    def note_capture_end(self, step: int) -> None:
        """The capture/eviction is over. Before the one check: schedule it
        ``warm_steps`` from now. After it: restore the SAME fixed cap."""
        if not self.active:
            return
        self._capturing = False
        if not self.checked:
            self._check_at_step = int(step) + int(self.config.warm_steps)
            return
        # A capture after the startup check allocated a new private pool:
        # re-verify the same fixed provisioning against what is left (fail
        # loud), then restore the SAME cap (reserved + free is unchanged by
        # a pool moving bytes from free to reserved).
        self._verify(int(step), after_capture=True)
        if self.config.enforce and self.cap_bytes and self.total:
            self._set_fraction(min(1.0, self.cap_bytes / float(self.total)), "restoring the cap")

    # --- per step -----------------------------------------------------------------

    def observe_step(self, step: int) -> dict[str, float]:
        """Step-end bookkeeping on the training thread: the one startup check
        when due, then host-counter telemetry. Budget faults are fatal."""
        if not self.active:
            return {"cuda_budget_enabled": 0.0}
        step = int(step)
        if self._check_at_step is None and not self.checked:
            self._check_at_step = step + int(self.config.warm_steps)
        if not self.checked and not self._capturing and step >= int(self._check_at_step):
            self._check(step)
        every = int(self.config.log_every)
        due = every > 0 and (self._last_log_step is None or step - self._last_log_step >= every)
        if not due and self._last_metrics is not None:
            # MFU: no allocator/driver query between log steps -- the row
            # carries the last sample (and the live failed-cohort count).
            metrics = dict(self._last_metrics)
            metrics["cuda_budget_failed_cohorts"] = float(_failed_cohorts())
            metrics["cuda_budget_checked"] = 1.0 if self.checked else 0.0
            metrics["cuda_budget_fraction"] = float(self.fraction)
            metrics["cuda_budget_cap_mb"] = self.cap_bytes / _MB
            return metrics
        self._last_log_step = step
        backend = self._backend
        stats = backend.memory_stats()
        allocated = int(stats.get("allocated_bytes.all.current", 0))
        reserved = int(stats.get("reserved_bytes.all.current", 0))
        retries = int(stats.get("num_alloc_retries", 0))
        ooms = int(stats.get("num_ooms", 0))
        try:
            free, _total = backend.mem_get_info()   # telemetry only
        except Exception:  # noqa: BLE001
            free = -1
        failed = _failed_cohorts()
        metrics = {
            "cuda_budget_enabled": 1.0,
            "cuda_budget_checked": 1.0 if self.checked else 0.0,
            "cuda_budget_enforced": 1.0 if (self.checked and self.config.enforce) else 0.0,
            "cuda_budget_fraction": float(self.fraction),
            "cuda_budget_cap_mb": self.cap_bytes / _MB,
            "cuda_budget_allocated_mb": allocated / _MB,
            "cuda_budget_reserved_mb": reserved / _MB,
            "cuda_budget_free_mb": free / _MB,
            "cuda_budget_unreserved_mb": max(0, self.total - reserved) / _MB,
            "cuda_budget_alloc_retries": float(retries),
            "cuda_budget_ooms": float(ooms),
            "cuda_budget_lane_slots_mb": self.slots_bytes / _MB,
            "cuda_budget_merge_headroom_mb": self.merge_headroom / _MB,
            "cuda_budget_failed_cohorts": float(failed),
            "cuda_budget_underprovisioned": float(self.underprovisioned_events),
        }
        self._last_metrics = metrics
        self._log(
            "cuda_budget "
            f"rank={self._rank} step={step} "
            f"alloc_mb={allocated / _MB:.0f} reserved_mb={reserved / _MB:.0f} "
            f"free_mb={free / _MB:.0f} cap_mb={self.cap_bytes / _MB:.0f} "
            f"alloc_retries={retries} ooms={ooms} "
            f"checked={int(self.checked)} failed_cohorts={failed}"
        )
        return metrics

    def _check(self, step: int) -> None:
        free, reserved = self._verify(step, after_capture=False)
        # never below what is reserved right now (warn mode on a tight rank:
        # a cap under live demand would only turn it into an allocator OOM)
        self.cap_bytes = max(
            int(free) + int(reserved) - int(self.config.driver_reserve_mb) * _MIB,
            int(reserved),
        )
        self.checked = True
        if self.config.enforce and self.total:
            self._set_fraction(min(1.0, self.cap_bytes / float(self.total)), "startup cap")
        self._log(
            f"cuda_budget=checked rank={self._rank} step={step} "
            f"cap_mb={self.cap_bytes / _MB:.0f} fraction={self.fraction:.4f} "
            f"enforced={int(bool(self.config.enforce))}"
        )

    def _verify(self, step: int, *, after_capture: bool) -> tuple[int, int]:
        """free >= lane slots + merge headroom + driver reserve + margin, or
        CudaBudgetUnderprovisioned. Returns (free, reserved)."""
        backend = self._backend
        # ORDER MATTERS (Review r23): residency is sampled BEFORE free memory.
        # A state becomes READY only after its bytes were allocated, so any
        # allocation or READY transition racing this check is either already
        # out of `free` and not credited, or neither -- never credited twice.
        held = 0
        if self._resident_bytes is not None:
            held = max(0, min(int(self._resident_bytes()), self.slots_bytes))
        # ...and allocator `reserved` BEFORE free as well (Review r24): an
        # allocation racing the two reads then shows in neither sum's favour
        # (old reserved + new, smaller free): the cap reserved+free-reserve
        # can only come out LOW, never double-count a segment.
        reserved = backend.reserved()
        free, _total = backend.mem_get_info()
        # lane states already allocated count toward their own provisioning
        need = self.required_free_bytes() - held
        line = (
            f"rank={self._rank} step={step} total_mb={self.total / _MB:.0f} "
            f"free_mb={free / _MB:.0f} reserved_mb={reserved / _MB:.0f} "
            f"need_mb={need / _MB:.0f} (resident lane states {held / _MB:.0f} MB "
            f"credited; lane slots {self.slots} x "
            f"{self.per_key_bytes / _MB:.2f} MB = {self.slots_bytes / _MB:.0f} + merge "
            f"{self.max_cohort} x {self.per_key_bytes / _MB:.2f} MB = "
            f"{self.merge_headroom / _MB:.0f} + driver reserve "
            f"{self.config.driver_reserve_mb} MiB + margin {self.config.margin_mb} MiB)"
        )
        if free < need:
            self._log(f"cuda_budget=UNDERPROVISIONED {line}")
            self.underprovisioned_events += 1
            if self.config.underprovisioned == "warn":
                return int(free), int(reserved)
            raise CudaBudgetUnderprovisioned(
                f"device memory cannot hold this configuration"
                f"{' after a graph capture' if after_capture else ''}: {line}. "
                "Lower MESH_STATE_READY_MAX / MESH_STATE_MAX_APPLY_PER_POLL or the "
                "per-rank footprint."
            )
        self._log(f"cuda_budget=verified {line}")
        return int(free), int(reserved)

    def _set_fraction(self, fraction: float, what: str) -> None:
        try:
            self._backend.set_fraction(float(fraction))
        except Exception as error:  # noqa: BLE001
            raise CudaBudgetCapFailed(
                f"rank {self._rank}: set_per_process_memory_fraction({fraction:.4f}) "
                f"failed ({what}): {error!r}; set {ENV_ENFORCE}=0 to run without the cap"
            ) from None
        self.fraction = float(fraction)


    # --- owner adoption --------------------------------------------------------

    def adoption_headroom(self) -> dict:
        """Is this rank's GPU genuinely full? (the adopter's pre-CAS vote)

        A SANITY FLOOR, not a prediction of the adoption's growth (b131: every
        learner refused slot 12 with 1.5-2.4 GB device free and GBs of idle
        cache, so the slot stayed unowned for good). Refuse only when device
        free (``cudaMemGetInfo``) + the default pool's reusable cached blocks
        (CUDA-graph private pools excluded) < ``adoption_floor_mb``. No driver
        reserve, margin or adoption reserve is subtracted: an adopter that
        later OOMs dies as an owner and the normal failover adopts again,
        while a false refusal leaves the slot permanently unowned. A probe
        that RAISES is a refusal (unknown memory). One driver query and one
        allocator snapshot: call only at adoption time."""
        if not self.active:
            return {"ok": True, "reason": "no_cuda_budget"}
        try:
            # cache BEFORE free: a segment mapped between the reads is missing
            # from both sums (low). A segment RELEASED between them (only
            # empty_cache at a recapture boundary) could count twice; accepted
            # for a sanity floor (the reads are not atomic)
            reusable = max(0, int(self._backend.reusable_cache_bytes()))
            free, _total = self._backend.mem_get_info()
        except Exception as error:  # noqa: BLE001 - unknown headroom is a refusal
            return {"ok": False, "reason": f"gpu_headroom_probe_failed:{type(error).__name__}"}
        available = max(0, int(free)) + reusable
        floor = int(self.config.adoption_floor_mb) * _MIB
        ok = available >= floor
        return {
            "ok": bool(ok),
            "reason": "gpu_headroom" if ok else "gpu_headroom_insufficient",
            "available_mb": round(available / _MB, 1),
            "floor_mb": round(floor / _MB, 1),
            "free_mb": round(int(free) / _MB, 1),
            "reusable_cache_mb": round(reusable / _MB, 1),
        }


# --- process registry ------------------------------------------------------------
# One budget per process (one GPU per rank); the promotion trigger's adopter
# vote reads it without a constructor dependency.

_PROCESS_BUDGET: "CudaMemoryBudget | None" = None


def install_process_budget(budget: "CudaMemoryBudget | None") -> None:
    global _PROCESS_BUDGET
    _PROCESS_BUDGET = budget


def process_budget() -> "CudaMemoryBudget | None":
    return _PROCESS_BUDGET


def adoption_headroom_verdict() -> dict:
    """The process budget's adoption verdict (ok=True when there is none)."""
    budget = _PROCESS_BUDGET
    if budget is None:
        return {"ok": True, "reason": "no_cuda_budget"}
    return budget.adoption_headroom()


def _failed_cohorts() -> int:
    try:
        from mesh.runtime.async_expert_state import process_failed_cohorts

        return process_failed_cohorts()
    except Exception:  # noqa: BLE001
        return -1
