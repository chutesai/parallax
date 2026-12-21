"""Syncer merge: admitted cohort -> one class's consensus update (design v6/v7,
`ops/a0/SYNCER_ALGORITHM_20260904.md` sections 4.1-4.2).

Conventions shared with S1a (`syncer.py`) and S2 (`learner.py`):

* Every vector is FRAGMENT-FLAT: the fragment's tensors in canonical key
  order (sorted `TensorFragmentView.key`), each slice flattened row-major and
  concatenated (S2's `FragmentLayout`). A class's `F`, `Dd`, `Qbar` are
  fragment-flat with exact zeros outside the class's keys, so `outer_step`
  works on S1a's per-class `u[cls]` (fragment-shaped) and `publish` sums the
  classes.
* Packets are CSRC frames (`csrda_wire.encode_contribution`), one per
  (offer, class, lane): keys = the class's keys in canonical order, each key's
  `fresh` slot carries the lane's packet (the DEBT frame carries the debt
  packets in the `fresh` slot; `debt` slots are unused). That is what S2's
  learner emits. `decode_class_packet` BINDS a frame to its envelope: fragment
  id, produced version (`boundary_index`), box id, block size, value bits,
  every key's lane and numel, the class geometry hash, the lane's encoder
  semantic tag and the LanePacket's CID; a mismatch fails the round closed
  (`MergeResult.binding_error` -> `publish` halts, every disposition rejected).
* The `rda` class is encoded by the validated encoder as a UNIT DIRECTION
  (`_encode_fragment_lanes` divides the normal lane by its window norm), so
  its parameter-space packet is `deq(fresh) * g_norm` with `g_norm` from the
  envelope's `LanePacket` (`FragmentClassView.unit_domain`). The `avg` class
  and every debt packet are parameter-space.
* `Cohort.weights[offer_id]` is the FULL DD weight `w_i` (section 4.1,
  `admission.contributor_weight`). A missing weight falls back to
  `contributor_weight(tok, steps, 1.0, quality_exp)`.
* `|A|` is `|A_rda|` (section 4.2 title: "zero packets dropped before phi;
  |A| after dropping"): the admitted envelopes whose rda FRESH packet is
  nonzero. The min-cohort rule, `mass` and the density majority all use
  A_rda, deliberately NOT the admitted cohort: a box with a zero window
  carries no evidence (Review math r1 #9 is refuted by the design text). The
  rda merge counts A_rda from the DECODED packets (`sent > 0`); the avg merge
  cannot decode rda packets and uses the exact proxy `g_norm > 0` (hq4's top
  entry is always +-7 when the window is nonzero); a disagreement is logged
  in `stats["a_rda_proxy_mismatch"]`.
* `rho` is over envelopes with `g_norm > 0` (an idle box with leftover EF
  would otherwise inflate the fleet ratio through a zero denominator); with
  no such row it is undefined (NaN) and the controller skips it.
* `density` is `Envelope.density` (the fresh density the box reported;
  0 == unreported) else the syncer's schedule at `version * H`; the cohort's
  density is the weight-majority over A_rda (ties -> the LOWER density) and
  keys the candidate arm's r0 stage (outer.py).
* RDA cap rule (design 4.2, review math r1 / Review 1 / Review 5): the VALIDATED
  consumer's `F = phi(U) * N * min(1, A_max * cons)` for EVERY mode;
  `rda_cap_ref="qbar"` (`min(N, A_max * ||Qbar||)`) is a wave-2 protocol
  flip only, never a default.

Determinism (section 4.6 `reduction`): envelopes are folded sequentially in
sorted node order into fp32 accumulators; every coordinate of a packet is
touched exactly once per fold (gather, scale, add, scatter -- no fused
multiply-add); scalar statistics accumulate in float64 with numpy's
fixed-order (thread-independent) reductions and are rounded once.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from dataclasses import replace as dc_replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.coupled_sparse_rda import (
    CoupledSparseRDAConfig,
    _encode_block_packet,
    _linear_ramp,
)
from mesh.runtime.trunk_syncer.admission import contributor_weight
from mesh.runtime.trunk_syncer.wire import cid_of

logger = logging.getLogger(__name__)

CLS_RDA = "rda"
CLS_AVG = "avg"
CLASSES = (CLS_RDA, CLS_AVG)
ALL_CLASSES = (*CLASSES, "router_avg")
WIRE_LANE_OF_CLASS = {CLS_RDA: wire.LANE_NORMAL, CLS_AVG: wire.LANE_SENSITIVE, "router_avg": wire.LANE_SENSITIVE}

MEMORY_CONTROL = "control"
MEMORY_CANDIDATE = "candidate"
MEMORY_EF_ONLY = "ef_only"
MEMORY_DD_PLAIN = "dd_plain"
MEMORY_MODES = (MEMORY_CONTROL, MEMORY_CANDIDATE, MEMORY_EF_ONLY, MEMORY_DD_PLAIN)

RADIAL_AUTO = "auto"
RADIAL_RAW = "raw"
RADIAL_SENT = "sent"
RADIAL_TARGETS = (RADIAL_AUTO, RADIAL_RAW, RADIAL_SENT)

LANE_FRESH = "fresh"
LANE_DEBT = "debt"
# Encoder tags whose CSRC `semantic_hash` a lane frame may carry: S2's learner
# and this module's test/bench encoder. The semantic binds fresh vs debt.
ENCODER_TAGS = ("trunk-learner-v1", "trunk-syncer-test")

_CONS_EPS = 1e-12
_TINY = float(np.finfo(np.float32).tiny)
_DAMPING_ON = ("1", "on", "true", "yes")
_DAMPING_OFF = ("0", "off", "false", "no")
_DAMPING_VALUES = ("auto",) + _DAMPING_ON + _DAMPING_OFF
# canary wrapper names that differ from MESH_TRUNK_<FIELD_UPPER>
_ENV_SPECIAL = {
    "outer_momentum_rule": "MESH_OUTER_MOMENTUM_RULE",
    "memory_mode": "MESH_TRUNK_MEMORY",
    "learner_weight": "MESH_CSRDA_LEARNER_WEIGHT",
    "merge_rule": "MESH_TRUNK_RDA",
    "debt_lane": "MESH_TRUNK_DEBT_LANE",
}


class PacketBindingError(ValueError):
    """A CSRC frame does not belong to the (envelope, class, lane, version)
    it was presented for. The round fails closed (halt, full re-credit)."""


# --------------------------------------------------------------------------
# configuration (section 11 knobs + the CoupledSparseRDAConfig constants)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SyncerConfig:
    """Section 11 knobs (env `MESH_TRUNK_<FIELD_UPPER>`; `memory_mode` <-
    `MESH_TRUNK_MEMORY`, `learner_weight` <- `MESH_CSRDA_LEARNER_WEIGHT`;
    S1a's `syncer_config_from_env` does the parsing) plus the validated
    `CoupledSparseRDAConfig` constants. Schedules are strings so the env
    parser can pass them verbatim; `sensitive_density = 0` means "follow the
    density schedule" (section 9: 0.125 -> 0.0625, the learner's default)."""

    memory_mode: str = MEMORY_CONTROL
    outer_lr: float = 0.7
    density_schedule: str = "0:0.125,4096:0.0625"
    debt_density_ratio: float = 0.25
    debt_offer_scale: float = 1.0
    sensitive_density: float = 0.0
    ef_beta: float = 1.0
    debt_max_age: int = 16
    debt_leak_threshold: float = 3.0
    debt_leak_decay: float = 0.9
    debt_leak_after: int = 10
    rda_amp: str = "1.5:4.0@64"
    # RDA amplification cap reference: "cons" = the validated consumer
    # (`F = phi(U) * N * min(1, A_max * cons)`), the default for EVERY mode;
    # "qbar" = the packet-mean cap `min(N, A_max * ||Qbar||)`, a wave-2
    # protocol flip (MESH_TRUNK_RDA_CAP_REF=qbar) and never a default.
    rda_cap_ref: str = "cons"
    # wave-2 protocol flips (canary wrappers): MESH_TRUNK_RDA=mean replaces the
    # rda class's RDA by the plain weighted mean; MESH_TRUNK_DEBT_LANE=0 is the
    # single-lane EF arm (debt_density_ratio 0, any debt frame ignored and
    # fully re-credited); MESH_TRUNK_EXCESS_DEBT_DAMPING=1 with memory_mode
    # control is `control_c` = CONTROL + (c) only ("auto" = candidate only).
    merge_rule: str = "rda"
    debt_lane: bool = True
    excess_debt_damping: str = "auto"
    # runtime configuration epoch (S1a's `reconfigure` bumps it when an arm
    # flip lands at a fragment boundary): the outer step caps the momentum
    # exposure on the first version after a change (review r-final #8)
    config_epoch: int = 0
    min_cohort: int = 3
    rms_clip: float = float("inf")
    radial_target: str = RADIAL_AUTO
    weight_quality_exp: float = 1.0
    learner_weight: float = 1.0
    quorum_owners: int = 1
    grace_gamma: float = 0.5
    close_budget: str = "period"
    r0_warmup_versions: int = 16
    # after warm-up r0 is frozen (design); a positive alpha keeps a slow EMA
    # tracking instead (open question G3.3: EF grows past the warm-up transient)
    r0_track_alpha: float = 0.0
    absolute_every: int = 8
    keep_blobs: int = 8
    rewarm_steps: int = 24
    fragments: int = 24
    H: int = 24
    tau: int = 2
    hydrate_mbps: float = 24.0
    block_size: int = 4096
    value_bits: int = 4
    # fold workers over COORDINATE ranges (never over contributors): 0 = env
    # MESH_TRUNK_FOLD_WORKERS, else torch.get_num_threads(). Any K gives the
    # same bytes (each coordinate sees its adds in sorted envelope order).
    fold_workers: int = 0
    # packet DECODE prefetch threads (decoding is pure and order-free; numpy
    # and hashlib release the GIL): 0 = env MESH_TRUNK_DECODE_WORKERS, else
    # min(4, torch.get_num_threads()). Folds still run in sorted order.
    decode_workers: int = 0
    # ---- CoupledSparseRDAConfig constants (the validated recipe) ----------
    ramp_boundaries: int = 64
    momentum_start: float = 0.2
    momentum_end: float = 0.7
    momentum_alignment_floor: float = 0.0
    momentum_alignment_full: float = 0.5
    momentum_cap_start: float = 0.25
    momentum_cap_end: float = 0.75
    debt_offer_cap_start: float = 0.25
    debt_offer_cap_end: float = 0.5
    combined_stale_cap_start: float = 0.5
    combined_stale_cap_end: float = 1.0
    negative_momentum_decay: float = 0.25
    sensitive_momentum_scale: float = 0.5
    dd_plain_momentum: float = 0.9
    # ---- publication bounds hook (section 4.3; S1a's engine also checks) --
    max_aggregate_rms: float = float("inf")
    max_aggregate_abs: float = float("inf")
    max_cumulative_rms: float = float("inf")
    cumulative_window: int = 24
    publication_residual: bool = False
    outer_momentum_rule: str = "gated"
    # Sealed legacy_trunk_home.outer_arithmetic. 0 (key absent): the scalars of the outer step and of the
    # publication statistics as before (the debt scale of the combined stale cap and the stored momentum
    # norm come from single precision library reductions, whose last bits depend on the processor type,
    # the vector width, the thread count and the library version). 1: every one of them from the
    # fixed-order double precision sums f64_norm / f64_dot, so that the published bytes, the controller
    # state and the record are the same on every host. Pinned in each version record; a replay reads it
    # from the record.
    outer_arithmetic: int = 0

    def validate(self) -> None:
        from mesh.runtime.lambda_seal import LambdaSealRefusal
        if self.outer_arithmetic not in (0, 1):
            raise ValueError(f"outer_arithmetic must be 0 (library reductions) or 1 (fixed order), got {self.outer_arithmetic!r}")
        if self.outer_momentum_rule not in ("gated", "force_apply_0.9_capped"):
            raise LambdaSealRefusal(f"MESH_OUTER_MOMENTUM_RULE invalid: {self.outer_momentum_rule!r}")
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {MEMORY_MODES}, got {self.memory_mode!r}")
        if self.radial_target not in RADIAL_TARGETS:
            raise ValueError(f"radial_target must be one of {RADIAL_TARGETS}, got {self.radial_target!r}")
        if not (0.0 < self.outer_lr <= 1.0):
            raise ValueError("outer_lr must be in (0, 1]")
        if self.min_cohort < 1:
            raise ValueError("min_cohort must be >= 1")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.value_bits != 4:
            raise ValueError("the publication codec is hq4: value_bits must be 4")
        if self.H < 1:
            raise ValueError("H must be >= 1")
        if self.r0_warmup_versions < 1:
            raise ValueError("r0_warmup_versions must be >= 1")
        if not (0.0 <= self.r0_track_alpha < 1.0):
            raise ValueError("r0_track_alpha must be in [0, 1)")
        if not (0.0 <= self.dd_plain_momentum < 1.0):
            raise ValueError("dd_plain_momentum must be in [0, 1)")
        if self.rda_cap_ref not in ("qbar", "cons"):
            raise ValueError("rda_cap_ref must be 'qbar' or 'cons'")
        if self.merge_rule not in ("rda", "mean"):
            raise ValueError("merge_rule must be 'rda' or 'mean'")
        if str(self.excess_debt_damping).lower() not in _DAMPING_VALUES:
            raise ValueError("excess_debt_damping must be auto|1|0 (on|off)")
        if not self.debt_lane and self.debt_density_ratio != 0.0:
            raise ValueError("debt_lane off requires debt_density_ratio == 0 (single-lane EF)")
        if not (0.0 <= self.sensitive_density <= 1.0):
            raise ValueError("sensitive_density must be in [0, 1] (0 = follow the schedule)")
        self.density_schedule_parsed()
        self.rda_amp_parsed()

    def damping_enabled(self) -> bool:
        """Excess-debt damping (c): candidate by default; any mode when the
        flag says on; never when it says off."""
        flag = str(self.excess_debt_damping).lower()
        if flag in _DAMPING_ON:
            return True
        if flag in _DAMPING_OFF:
            return False
        return self.memory_mode == MEMORY_CANDIDATE

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "SyncerConfig":
        """Section 11 environment: every scalar field from MESH_TRUNK_<FIELD_UPPER>
        plus the canary wrappers' names (`MESH_TRUNK_MEMORY`, `MESH_CSRDA_LEARNER_WEIGHT`,
        `MESH_TRUNK_RDA` -> merge_rule, `MESH_TRUNK_DEBT_LANE=0` -> debt_lane off +
        debt_density_ratio 0, `MESH_TRUNK_RDA_CAP_REF`, `MESH_TRUNK_EXCESS_DEBT_DAMPING`).
        S1a's `syncer_config_from_env` calls this when present."""
        env = os.environ if env is None else env
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            var = _ENV_SPECIAL.get(f.name, "MESH_TRUNK_" + f.name.upper())
            if var not in env:
                continue
            raw = str(env[var]).strip()
            default = f.default
            if isinstance(default, bool):
                kwargs[f.name] = raw.lower() in ("1", "true", "yes", "on")
            elif isinstance(default, int):
                kwargs[f.name] = int(raw)
            elif isinstance(default, float):
                kwargs[f.name] = float(raw)
            else:
                kwargs[f.name] = raw
        if "debt_lane" in kwargs and not kwargs["debt_lane"]:
            kwargs["debt_density_ratio"] = 0.0
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    # -- schedules ---------------------------------------------------------

    def density_schedule_parsed(self) -> tuple[tuple[int, float], ...]:
        """"0:0.125,4096:0.0625" -> ((0, 0.125), (4096, 0.0625)), sorted by step."""
        out: list[tuple[int, float]] = []
        for item in str(self.density_schedule).split(","):
            item = item.strip()
            if not item:
                continue
            step_s, dens_s = item.split(":")
            step, dens = int(step_s), float(dens_s)
            if not (0.0 < dens <= 1.0):
                raise ValueError(f"density {dens} outside (0, 1] in schedule {self.density_schedule!r}")
            out.append((step, dens))
        if not out:
            raise ValueError("density_schedule is empty")
        out.sort()
        if out[0][0] != 0:
            raise ValueError("density_schedule must start at step 0")
        return tuple(out)

    def density_at_step(self, step: int) -> float:
        value = None
        for start, dens in self.density_schedule_parsed():
            if int(step) >= start:
                value = dens
        assert value is not None
        return float(value)

    def density_at_version(self, version: int) -> float:
        """Schedule fallback for an unreported density: the step the produced
        version corresponds to (`version * H`; the box's own report wins when
        the wire carries it, fragment offsets included)."""
        return self.density_at_step(max(0, int(version)) * int(self.H))

    def sensitive_density_at_step(self, step: int) -> float:
        return float(self.sensitive_density) if self.sensitive_density > 0.0 else self.density_at_step(step)

    def rda_amp_parsed(self) -> tuple[float, float, int]:
        """"1.5:4.0@64" -> (start, end, versions)."""
        text = str(self.rda_amp)
        ramp, _, versions_s = text.partition("@")
        start_s, _, end_s = ramp.partition(":")
        start = float(start_s)
        end = float(end_s) if end_s else start
        versions = int(versions_s) if versions_s else 1
        if start < 1.0 or end < 1.0:
            raise ValueError("rda_amp must be >= 1")
        if versions < 1:
            raise ValueError("rda_amp ramp length must be >= 1")
        return start, end, versions

    def rda_amp_at(self, version: int) -> float:
        """A_max at a one-based version (the validated linear ramp)."""
        start, end, versions = self.rda_amp_parsed()
        if versions <= 1:
            return end
        progress = min(1.0, max(0.0, (int(version) - 1) / float(versions - 1)))
        return _linear_ramp(start, end, progress)

    def effective_radial_target(self) -> str:
        """CONTROL and EF-ONLY (= CONTROL with mu_max = 0) use the raw window
        norm (section 4.1/4.5); CANDIDATE (a) and DD-PLAIN use the sent norm,
        unless the wave-2 knob flips it explicitly."""
        if self.radial_target == RADIAL_AUTO:
            return RADIAL_RAW if self.memory_mode in (MEMORY_CONTROL, MEMORY_EF_ONLY) else RADIAL_SENT
        return self.radial_target

    # -- bridges to the validated config ------------------------------------

    def coupled_config(self, *, step: int = 0, **overrides) -> CoupledSparseRDAConfig:
        """The `CoupledSparseRDAConfig` the validated box path would run with
        these constants (tests compare CONTROL against it)."""
        kwargs = dict(
            density=self.density_at_step(step),
            debt_density_ratio=self.debt_density_ratio,
            sensitive_density=self.sensitive_density_at_step(step),
            block_size=self.block_size,
            value_bits=self.value_bits,
            outer_lr=self.outer_lr,
            pull_lr=1.0,
            ramp_boundaries=self.ramp_boundaries,
            momentum_start=self.momentum_start,
            momentum_end=self.momentum_end,
            momentum_alignment_floor=self.momentum_alignment_floor,
            momentum_alignment_full=self.momentum_alignment_full,
            momentum_cap_start=self.momentum_cap_start,
            momentum_cap_end=self.momentum_cap_end,
            debt_offer_cap_start=self.debt_offer_cap_start,
            debt_offer_cap_end=self.debt_offer_cap_end,
            combined_stale_cap_start=self.combined_stale_cap_start,
            combined_stale_cap_end=self.combined_stale_cap_end,
            rda_max_amplification_start=self.rda_amp_parsed()[0],
            rda_max_amplification_end=self.rda_amp_parsed()[1],
            negative_momentum_decay=self.negative_momentum_decay,
            sensitive_momentum_scale=self.sensitive_momentum_scale,
        )
        kwargs.update(overrides)
        return CoupledSparseRDAConfig(**kwargs)

    @classmethod
    def from_coupled(cls, coupled: CoupledSparseRDAConfig, **overrides) -> "SyncerConfig":
        kwargs = dict(
            outer_lr=coupled.outer_lr,
            density_schedule=f"0:{coupled.density}",
            debt_density_ratio=coupled.debt_density_ratio,
            sensitive_density=coupled.sensitive_density,
            block_size=coupled.block_size,
            value_bits=coupled.value_bits,
            ramp_boundaries=coupled.ramp_boundaries,
            momentum_start=coupled.momentum_start,
            momentum_end=coupled.momentum_end,
            momentum_alignment_floor=coupled.momentum_alignment_floor,
            momentum_alignment_full=coupled.momentum_alignment_full,
            momentum_cap_start=coupled.momentum_cap_start,
            momentum_cap_end=coupled.momentum_cap_end,
            debt_offer_cap_start=coupled.debt_offer_cap_start,
            debt_offer_cap_end=coupled.debt_offer_cap_end,
            combined_stale_cap_start=coupled.combined_stale_cap_start,
            combined_stale_cap_end=coupled.combined_stale_cap_end,
            rda_amp=(
                f"{coupled.rda_max_amplification_start}:"
                f"{coupled.rda_max_amplification_end}@{coupled.ramp_boundaries}"
            ),
            negative_momentum_decay=coupled.negative_momentum_decay,
            sensitive_momentum_scale=coupled.sensitive_momentum_scale,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# --------------------------------------------------------------------------
# fragment geometry seen by one class
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FragmentClassView:
    """The keys of one merge class inside a fragment-flat vector.

    `offsets` are FRAGMENT offsets (so several class views share one flat
    vector of length `numel`); `shapes` are the per-key slice shapes the
    digest is taken at (`trunk_client.fragment_digest_of`). `unit_domain`
    says whether the packets are unit directions scaled by the envelope's
    `g_norm` (validated `rda` encode) or parameter-space (`avg`).
    """

    cls: str
    fragment_id: int
    keys: tuple[str, ...]
    offsets: tuple[int, ...]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    numel: int
    block_size: int = 4096
    value_bits: int = 4
    unit_domain: bool | None = None

    def __post_init__(self) -> None:
        if self.cls not in ALL_CLASSES:
            raise ValueError(f"unknown merge class {self.cls!r}")
        n = len(self.keys)
        if not (len(self.offsets) == len(self.numels) == len(self.shapes) == n):
            raise ValueError("class view key/offset/numel/shape lengths differ")
        for off, k, shape in zip(self.offsets, self.numels, self.shapes):
            if k < 1 or off < 0 or off + k > self.numel:
                raise ValueError("class view slice outside the fragment vector")
            if shape and math.prod(shape) != k:
                raise ValueError("class view shape does not match numel")

    @property
    def is_unit_domain(self) -> bool:
        return (self.cls == CLS_RDA) if self.unit_domain is None else bool(self.unit_domain)

    @property
    def class_numel(self) -> int:
        return int(sum(self.numels))

    @property
    def wire_lane(self) -> int:
        return WIRE_LANE_OF_CLASS[self.cls]

    def geometry_hash(self) -> int:
        return wire.geometry_hash(
            [(key, int(n), self.wire_lane) for key, n in zip(self.keys, self.numels)],
            block_size=int(self.block_size),
            value_bits=int(self.value_bits),
        )

    @classmethod
    def from_layout(
        cls, layout: Any, cls_name: str, *, block_size: int = 4096, value_bits: int = 4,
        unit_domain: bool | None = None,
    ) -> "FragmentClassView":
        """From S2's `FragmentLayout` (duck-typed: key_order, offsets, numels,
        shapes, numel, fragment_id, class_of)."""
        keys, offs, nums, shapes = [], [], [], []
        for key, off, n, shape in zip(layout.key_order, layout.offsets, layout.numels, layout.shapes):
            if layout.class_of(key) != cls_name:
                continue
            keys.append(str(key))
            offs.append(int(off))
            nums.append(int(n))
            shapes.append(tuple(int(s) for s in shape))
        return cls(
            cls=cls_name, fragment_id=int(layout.fragment_id), keys=tuple(keys), offsets=tuple(offs),
            numels=tuple(nums), shapes=tuple(shapes), numel=int(layout.numel),
            block_size=int(block_size), value_bits=int(value_bits), unit_domain=unit_domain,
        )

    @classmethod
    def single(
        cls, cls_name: str, numels: Sequence[int], *, fragment_id: int = 0, offset: int = 0,
        numel: int | None = None, keys: Sequence[str] | None = None, block_size: int = 4096,
        value_bits: int = 4, unit_domain: bool | None = None,
    ) -> "FragmentClassView":
        """A class occupying contiguous keys starting at `offset` (tests,
        benches, and the no-view fallback)."""
        nums = tuple(int(n) for n in numels)
        offs, off = [], int(offset)
        for n in nums:
            offs.append(off)
            off += n
        total = off if numel is None else int(numel)
        names = tuple(keys) if keys is not None else tuple(f"{cls_name}{i}" for i in range(len(nums)))
        return cls(
            cls=cls_name, fragment_id=int(fragment_id), keys=names, offsets=tuple(offs), numels=nums,
            shapes=tuple((n,) for n in nums), numel=total, block_size=int(block_size),
            value_bits=int(value_bits), unit_domain=unit_domain,
        )


def class_views(layout: Any, *, block_size: int = 4096, value_bits: int = 4) -> dict[str, FragmentClassView]:
    """`views[cls]` for every class the layout has keys for (S1a's `views[p]`)."""
    out: dict[str, FragmentClassView] = {}
    for cls_name in ALL_CLASSES:
        view = FragmentClassView.from_layout(layout, cls_name, block_size=block_size, value_bits=value_bits)
        if view.keys:
            out[cls_name] = view
    return out


def all_keys_of(views: Mapping[str, FragmentClassView] | None) -> list[tuple[str, int, int, tuple[int, ...], str]]:
    """(key, offset, numel, shape, cls) over every class view, by offset."""
    rows: list[tuple[str, int, int, tuple[int, ...], str]] = []
    for cls_name, view in (views or {}).items():
        if view is None:
            continue
        for key, off, n, shape in zip(view.keys, view.offsets, view.numels, view.shapes):
            rows.append((key, int(off), int(n), tuple(shape), str(cls_name)))
    rows.sort(key=lambda r: r[1])
    for a, b in zip(rows, rows[1:]):
        if a[1] + a[2] > b[1]:
            raise ValueError(f"class views overlap at {b[0]!r}")
    return rows


# --------------------------------------------------------------------------
# packets
# --------------------------------------------------------------------------

@dataclass
class SparseVec:
    """Unique fragment-flat positions with fp32 values (one decoded lane).
    Entries are in block order (key by key, block by block, as the frame
    stores them); `ent[b]` is the entry offset where global block `b` of the
    class starts (`ent[-1]` = nnz), so the entries of any run of consecutive
    blocks are one contiguous slice."""

    pos: torch.Tensor
    vals: torch.Tensor
    ent: np.ndarray | None = None
    density: float = 0.0      # the density the frame was ACTUALLY encoded at (k / block_size; dense = 1)

    @property
    def nnz(self) -> int:
        return int(self.pos.numel())


def class_blocks(view: FragmentClassView) -> tuple[np.ndarray, np.ndarray]:
    """(pos_lo, pos_hi) of every block of the class in order (blocks are per
    key, the codec's grid; the last block of a key is cut at its numel)."""
    los, his = [], []
    bs = int(view.block_size)
    for off, n in zip(view.offsets, view.numels):
        nb = (int(n) + bs - 1) // bs
        starts = int(off) + bs * np.arange(nb, dtype=np.int64)
        los.append(starts)
        his.append(np.minimum(starts + bs, int(off) + int(n)))
    if not los:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(los), np.concatenate(his)


def coordinate_ranges(view: FragmentClassView, workers: int) -> list[tuple[int, int, int, int]]:
    """Split the class's block list into `workers` runs of consecutive blocks:
    (block_lo, block_hi, pos_lo, pos_hi) per run. A run's entries in every
    packet are the contiguous slice [ent[block_lo], ent[block_hi])."""
    los, his = class_blocks(view)
    total = int(los.size)
    if total == 0:
        return []
    k = max(1, min(int(workers), total))
    bounds = np.linspace(0, total, k + 1).astype(np.int64)
    out = []
    for c in range(k):
        b0, b1 = int(bounds[c]), int(bounds[c + 1])
        if b1 > b0:
            out.append((b0, b1, int(los[b0]), int(his[b1 - 1])))
    return out


@dataclass(frozen=True)
class PacketBinding:
    """What a lane frame must match (section 5 admission, re-checked at merge)."""

    fragment_id: int
    version: int            # the PRODUCED version == the frame's boundary_index
    box_id: int
    lane: str               # "fresh" | "debt"
    cid: str = ""           # LanePacket.fresh_cid / debt_cid ("" = not checked)


def lane_semantic_hashes(cls_name: str, lane: str) -> frozenset:
    return frozenset(
        wire.semantic_hash({"encoder": tag, "cls": cls_name, "lane": lane}) for tag in ENCODER_TAGS
    )


def _view_from_contribution(contrib: wire.Contribution, cls_name: str) -> FragmentClassView:
    """No-view fallback: the class covers the frame's keys back to back."""
    return FragmentClassView.single(
        cls_name, [int(k.numel) for k in contrib.keys], fragment_id=int(contrib.fragment_id),
        block_size=int(contrib.block_size), value_bits=int(contrib.value_bits),
    )


def _bind(contrib: wire.Contribution, view: FragmentClassView, cls_name: str, binding: PacketBinding | None,
          *, inferred_view: bool, blob: bytes) -> None:
    if len(contrib.keys) != len(view.keys):
        raise PacketBindingError(f"packet carries {len(contrib.keys)} keys, class view has {len(view.keys)}")
    if int(contrib.block_size) != int(view.block_size):
        raise PacketBindingError(f"packet block_size {contrib.block_size} != view {view.block_size}")
    if int(contrib.value_bits) != int(view.value_bits):
        raise PacketBindingError(f"packet value_bits {contrib.value_bits} != view {view.value_bits}")
    for i, (ck, numel) in enumerate(zip(contrib.keys, view.numels)):
        if int(ck.numel) != int(numel):
            raise PacketBindingError(f"packet key[{i}] numel {ck.numel} != view {numel}")
        if int(ck.lane) != int(view.wire_lane):
            raise PacketBindingError(f"packet key[{i}] lane {ck.lane} != class {cls_name!r} lane {view.wire_lane}")
    if not inferred_view and int(contrib.geometry_hash) != int(view.geometry_hash()):
        raise PacketBindingError("packet geometry hash != class view geometry")
    if binding is None:
        return
    if int(contrib.fragment_id) != int(binding.fragment_id):
        raise PacketBindingError(f"packet fragment {contrib.fragment_id} != {binding.fragment_id}")
    if int(contrib.boundary_index) != int(binding.version):
        raise PacketBindingError(f"packet boundary {contrib.boundary_index} != produced version {binding.version}")
    if int(contrib.box_id) != int(binding.box_id):
        raise PacketBindingError(f"packet box {contrib.box_id} != envelope node {binding.box_id}")
    if int(contrib.semantic_hash) not in lane_semantic_hashes(cls_name, binding.lane):
        raise PacketBindingError(f"packet semantic is not a {cls_name!r} {binding.lane} lane frame")
    if binding.cid and cid_of(bytes(blob)) != str(binding.cid):
        raise PacketBindingError(f"packet bytes do not match the envelope's {binding.lane} cid")


def decode_class_packet(
    blob: bytes, view: FragmentClassView | None, *, cls_name: str = CLS_RDA, binding: PacketBinding | None = None,
) -> SparseVec:
    """One CSRC lane frame -> fragment-flat sparse vector. Dequantization is
    the codec's own (`int8 -> f32`, then `* scale`), padding positions are
    dropped, positions are unique (enforced by the wire decoder). With a
    `binding` the frame's normative header is checked against the envelope
    (fragment, produced version, box, lane semantic, CID) and the class view
    (geometry, lanes, numels, block size, value bits)."""
    contrib = wire.decode_contribution(bytes(blob))
    inferred = view is None
    if view is None:
        view = _view_from_contribution(contrib, cls_name)
    _bind(contrib, view, cls_name, binding, inferred_view=inferred, blob=blob)
    bs = int(contrib.block_size)
    pos_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    ent_parts: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
    base = 0
    for ck, off, numel in zip(contrib.keys, view.offsets, view.numels):
        pkt = ck.fresh
        nb = int(ck.n_blocks)
        if pkt.values.dtype == np.int8:
            selected = pkt.values.astype(np.float32) * pkt.scales[:, None]
        else:
            selected = pkt.values.astype(np.float32)
        if pkt.sparse:
            k = int(pkt.k)
            block_of = np.arange(nb, dtype=np.int64)[:, None]
            p = (block_of * bs + pkt.indices.astype(np.int64)).reshape(-1)
            v = selected.reshape(-1)
            keep = p < numel
            if not bool(keep.all()):
                p = p[keep]   # padding entries live in the LAST block only
                v = v[keep]
        else:
            k = bs
            v = selected.reshape(-1)[:numel]
            p = np.arange(int(numel), dtype=np.int64)
        kept = int(p.size)
        # entry offsets of this key's blocks: k per block, the last block holds the rest
        starts = base + k * np.arange(1, nb, dtype=np.int64)
        ent_parts.append(np.concatenate([starts, np.array([base + kept], dtype=np.int64)]))
        base += kept
        pos_parts.append(p + int(off))
        val_parts.append(np.ascontiguousarray(v, dtype=np.float32))
    pos = np.concatenate(pos_parts) if pos_parts else np.zeros(0, dtype=np.int64)
    vals = np.concatenate(val_parts) if val_parts else np.zeros(0, dtype=np.float32)
    ent = np.concatenate(ent_parts)
    first = contrib.keys[0].fresh if contrib.keys else None
    used = 1.0 if first is None or not first.sparse else min(1.0, float(first.k) / float(bs))
    return SparseVec(
        torch.from_numpy(np.ascontiguousarray(pos)), torch.from_numpy(np.ascontiguousarray(vals)), ent, density=used,
    )


def block_packet_to_wire(packet) -> wire.Packet:
    """torch `_BlockPacket` -> `csrda_wire.Packet` (the learner's conversion)."""
    values = packet.values.detach().cpu().numpy()
    scales = packet.scales.detach().cpu().numpy() if packet.scales.numel() else None
    indices = packet.indices.detach().cpu().numpy().astype(np.uint16) if packet.indices is not None else None
    k = int(packet.values.shape[1]) if packet.values.ndim == 2 else int(packet.block_size)
    return wire.Packet(sparse=not packet.dense, k=k, values=values, scales=scales, indices=indices)


def encode_class_packets(
    per_key: Sequence[torch.Tensor], view: FragmentClassView, *, density: float, box_id: int,
    boundary_index: int = 1, summary: np.ndarray | None = None, semantic: str = LANE_FRESH,
    encoder_tag: str = "trunk-syncer-test", applied_seq: int = 0,
) -> bytes:
    """Encode one lane of one class with the validated block codec into the
    CSRC frame `decode_class_packet` reads (tests, benches; S2 has its own
    identical framing). `per_key[i]` is the packet-domain tensor of
    `view.keys[i]` (unit direction for `rda`, parameter space for `avg`)."""
    if len(per_key) != len(view.keys):
        raise ValueError("one tensor per class key")
    keys = []
    for tensor, numel in zip(per_key, view.numels):
        if int(tensor.numel()) != int(numel):
            raise ValueError("packet tensor numel != view numel")
        packet = _encode_block_packet(
            tensor.detach().float().reshape(-1), density=float(density),
            block_size=int(view.block_size), value_bits=int(view.value_bits),
        )
        keys.append(
            wire.ContributionKey(
                numel=int(packet.numel), n_blocks=int(packet.n_blocks), lane=view.wire_lane,
                fresh=block_packet_to_wire(packet), debt=None,
            )
        )
    if summary is None:
        summary = np.zeros(8, dtype=np.float32)
    return wire.encode_contribution(
        wire.Contribution(
            fragment_id=int(view.fragment_id), boundary_index=int(boundary_index), box_id=int(box_id),
            geometry_hash=view.geometry_hash(),
            semantic_hash=wire.semantic_hash({"encoder": encoder_tag, "cls": view.cls, "lane": semantic}),
            topology_digest=0, ref_hash=0, summary=np.asarray(summary, dtype=np.float32),
            block_size=int(view.block_size), value_bits=int(view.value_bits), keys=keys,
            applied_seq=int(applied_seq),
        )
    )


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------

@dataclass
class MergeResult:
    """Section 4.2 output for one class. `F`, `Dd`, `Qbar` are fragment-flat
    fp32 (zeros outside the class); `support` is the packets' union support
    (fresh and debt). `cancelled` marks the zero rule (exact cancellation /
    no consensus: never an accepted UPDATE); `binding_error` marks a frame
    that failed to bind (the round halts)."""

    cls: str
    F: torch.Tensor
    Dd: torch.Tensor
    Qbar: torch.Tensor
    cons: float
    N: float
    amp: float
    mass: float
    rho: float
    n_admitted: int
    n_nonzero: int = 0
    n_rda: int = 0                                  # |A_rda|
    density: float = 0.0                            # weight-majority fresh density over A_rda
    n_used: dict = field(default_factory=dict)      # offer_id -> n_i (0.0 dropped)
    sum_w: float = 0.0
    sum_w_nonzero: float = 0.0
    sum_w_rda: float = 0.0
    qbar_norm: float = 0.0
    F_norm: float = 0.0
    Dd_norm: float = 0.0
    radial_excess: float = 0.0
    amp_max: float = 1.0
    radial_target: str = RADIAL_RAW
    version: int = 0
    is_zero: bool = True
    cancelled: bool = False
    binding_error: str = ""
    support: torch.Tensor | None = None
    rows: tuple = ()
    stats: dict = field(default_factory=dict)
    phase_timings: dict = field(default_factory=dict)
    aux_stats: dict = field(default_factory=dict)


def dd_weight(c_tokens: int, c_steps: int, role_weight: float = 1.0, *, quality_exp: float = 1.0) -> float:
    """Section 4.1: w_i = tok_i * (tok_i / steps_i)^q * role_w_i."""
    return contributor_weight(int(c_tokens), int(c_steps), float(role_weight), quality_exp=float(quality_exp))


def nominal_full_weight(
    tokens_per_window: Sequence[float], *, H: int, role_weights: Sequence[float] | None = None,
    quality_exp: float = 1.0,
) -> float:
    """W_full (section 4.5 b): sum over live roster members of
    role_w * tok_nom * (tok_nom / H)^q  (= role_w * tok_nom^2 / H at q = 1),
    `tok_nom` the member's nominal tokens per H-step window. A roster
    constant per roster epoch."""
    roles = list(role_weights) if role_weights is not None else [1.0] * len(tokens_per_window)
    if len(roles) != len(tokens_per_window):
        raise ValueError("one role weight per member")
    total = 0.0
    for tok, role in zip(tokens_per_window, roles):
        total += dd_weight(int(round(float(tok))), int(H), float(role), quality_exp=quality_exp)
    return float(total)


def w_full_from_roster(
    roster: Mapping[int, Any], throughput: Mapping[int, Any], *, H: int, quality_exp: float = 1.0,
    learner_weight: float = 1.0, strict: bool = False,
) -> float:
    """W_full from S1a's roster (`canonical_root.Member`: weight, owner) and
    per-node `ThroughputClass` (max_tokens_per_step): tok_nom = ceiling
    tokens per step x H; role_w = Member.weight (x `learner_weight` for
    non-owners). A member WITHOUT a throughput class is refused at admission
    (`no_throughput_class`) and can never contribute, so it is correctly
    outside the denominator: it is skipped with a logged warning (not an
    under-estimate); `strict=True` raises instead."""
    toks, roles = [], []
    for node, member in sorted(roster.items()):
        tclass = throughput.get(node)
        if tclass is not None and not getattr(tclass, "active_for_mass", True):
            continue
        if tclass is None:
            if strict:
                raise ValueError(f"roster member {node} has no ThroughputClass: W_full undefined")
            logger.warning("W_full: roster member %s has no ThroughputClass (never admissible): skipped", node)
            continue
        nominal = getattr(tclass, "nominal_tokens_per_step", None)
        # Legacy rosters retain their old arithmetic until explicitly migrated.
        # Admission ceilings bound claims; declared nominal throughput sizes mass.
        tps = int(nominal if nominal is not None else getattr(tclass, "max_tokens_per_step", tclass))
        role = float(getattr(member, "weight", 1.0))
        if not bool(getattr(member, "owner", False)):
            role *= float(learner_weight)
        toks.append(tps * int(H))
        roles.append(role)
    return nominal_full_weight(toks, H=H, role_weights=roles, quality_exp=quality_exp)


def _np_f64(t) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t.reshape(-1), dtype=np.float64)
    return t.detach().reshape(-1).cpu().numpy().astype(np.float64)


def f64_norm(t) -> float:
    """Fixed-order (numpy pairwise, thread-independent) float64 norm of a tensor or an array.

    THE reduction for every scalar that reaches published or signed bytes, or a decision about what is
    merged (docs/ops/dynamic_fleet/CONTRACTS.md, "Fixed-order arithmetic"): the values are converted to
    double precision, multiplied element by element (one IEEE operation each, never fused with the
    addition) and added in the pairwise order written there. No BLAS, no tensor library reduction."""
    a = _np_f64(t)
    return float(math.sqrt(float(np.sum(np.square(a), dtype=np.float64))))


def f64_sum(t) -> float:
    """Fixed-order float64 sum of a tensor or an array (see `f64_norm`)."""
    return float(np.sum(_np_f64(t), dtype=np.float64))


def f64_dot(a, b) -> float:
    """Fixed-order float64 dot product of two tensors or arrays (see `f64_norm`)."""
    return float(np.sum(_np_f64(a) * _np_f64(b), dtype=np.float64))


def weighted_consensus_rda(
    vectors: torch.Tensor, weights: torch.Tensor, norms: torch.Tensor, *, max_amplification: float,
    min_cohort: int = 1, cap_ref: str = "cons",
) -> tuple[torch.Tensor, dict[str, float]]:
    """WEIGHTED consensus-tempered RDA, the dense oracle for `merge_class`
    (`coupled_sparse_rda.consensus_tempered_rda` is unweighted and stays
    untouched; the sequential fold in `merge_class` is the production
    definition, this is the test oracle). `vectors` [peers, n] parameter-space
    packets, `weights` [peers] DD weights, `norms` [peers] radial statistics
    n_i. Zero rows are dropped before phi; with fewer than `min_cohort`
    nonzero rows the plain weighted mean is returned.

        Qbar = sum w q / sum w ;  U = sum w phi(q) / sum w ;  N = sum w n / sum w
        F    = phi(U) * N * min(1, A_max * ||U||)         (cap_ref "cons", the validated rule)
             = phi(U) * min(N, A_max * ||Qbar||)          (cap_ref "qbar", wave-2 flip)
             = 0 when ||Qbar|| == 0 or ||U|| <= eps.
    """
    if vectors.ndim != 2:
        raise ValueError("vectors must be [peers, values]")
    if max_amplification < 1.0:
        raise ValueError("max_amplification must be >= 1")
    v = vectors.float()
    w = weights.double().reshape(-1)
    n = norms.double().reshape(-1)
    if w.numel() != v.shape[0] or n.numel() != v.shape[0]:
        raise ValueError("one weight and one norm per peer")
    row_norms = v.double().square().sum(dim=1).sqrt()
    keep = row_norms > 0
    zero = torch.zeros(v.shape[1], dtype=torch.float32)
    metrics = {"cons": 0.0, "N": 0.0, "qbar_norm": 0.0, "amp": 0.0, "F_norm": 0.0, "n_nonzero": int(keep.sum().item())}
    if not bool(keep.any()):
        return zero, metrics
    v, w, n, row_norms = v[keep], w[keep], n[keep], row_norms[keep]
    sum_w = float(w.sum().item())
    qbar = (v * (w / sum_w).float()[:, None]).sum(dim=0)
    u = (v * (w / sum_w / row_norms).float()[:, None]).sum(dim=0)
    cons = f64_norm(u)
    qbar_norm = f64_norm(qbar)
    n_mean = float((w * n).sum().item()) / sum_w
    metrics.update({"cons": cons, "N": n_mean, "qbar_norm": qbar_norm})
    if int(keep.sum().item()) < int(min_cohort):
        metrics.update({"amp": 1.0 if qbar_norm > 0 else 0.0, "F_norm": qbar_norm})
        return qbar, metrics
    if qbar_norm == 0.0 or cons <= _CONS_EPS:
        return zero, metrics
    if cap_ref == "qbar":
        radius = min(n_mean, float(max_amplification) * qbar_norm)
    else:
        radius = n_mean * min(1.0, float(max_amplification) * cons)
    f = u * np.float32(radius / cons)
    metrics.update({"amp": radius / qbar_norm, "F_norm": radius})
    return f, metrics


def _density_of(env: Any, lane: Any) -> float | None:
    for obj in (env, lane):
        d = getattr(obj, "density", None)
        if d is None:
            continue
        try:
            d = float(d)
        except (TypeError, ValueError):
            continue
        if math.isfinite(d) and d > 0.0:
            return d
    return None


def _weight_of(env: Any, weights: Mapping[str, float], cfg: SyncerConfig) -> float:
    if env.offer_id in weights:
        return float(weights[env.offer_id])
    return dd_weight(env.c_tokens, env.c_steps, 1.0, quality_exp=cfg.weight_quality_exp)


def rda_evidence(cohort: Any, cfg: SyncerConfig) -> dict[str, tuple[float, float | None]]:
    """A_rda as seen from any class WITHOUT decoding rda packets: offer_id ->
    (w_i, density) for every admitted envelope (canonical node order) whose
    rda lane is nonzero (`g_norm > 0`, exact for hq4 -- see the module
    docstring)."""
    out: dict[str, tuple[float, float | None]] = {}
    weights = cohort.weights or {}
    for env in sorted(cohort.envelopes, key=lambda e: int(e.node_id)):
        lane = _lane_of(env, CLS_RDA)
        if lane is None or not (float(lane.g_norm) > 0.0):
            continue
        if (env.offer_id, CLS_RDA) not in cohort.packets:
            continue
        w = _weight_of(env, weights, cfg)
        if math.isfinite(w) and w > 0.0:
            out[env.offer_id] = (w, _density_of(env, lane))
    return out


def majority_density(evidence: Mapping[str, tuple[float, float | None]], fallback: float) -> float:
    """Weight-majority fresh density over A_rda; `fallback` when the wire
    carries none. Ties break toward the LOWER density (later stage)."""
    tally: dict[float, float] = {}
    for w, d in evidence.values():
        if d is not None:
            tally[d] = tally.get(d, 0.0) + float(w)
    if not tally:
        return float(fallback)
    return sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _fold(acc: torch.Tensor, pos: torch.Tensor, vals: torch.Tensor, scale: float) -> None:
    """acc[pos] += scale * vals as two SEPARATE ops (scale, then one indexed
    add): no fused multiply-add. `pos` is unique within a packet (the wire
    decoder enforces it), so every coordinate receives exactly ONE IEEE add
    per fold and `index_add_` is bit-identical to gather -> add -> scatter
    whatever the thread count (no two adds ever race on one element)."""
    scaled = vals * np.float32(scale)
    acc.index_add_(0, pos, scaled)


def _fold_range(
    buffers: tuple, rng: tuple[int, int, int, int], fresh: SparseVec | None, fresh_vals: torch.Tensor | None,
    w_q: float, w_u: float, debt: SparseVec | None, w_d: float,
) -> None:
    """One coordinate range's share of one packet: the entries of blocks
    [b0, b1) are the contiguous slice [ent[b0], ent[b1]); positions are
    shifted into the range and folded into VIEWS of the dense buffers."""
    acc_q, acc_u, acc_d, support = buffers
    b0, b1, lo, hi = rng
    if fresh is not None and fresh_vals is not None:
        e0, e1 = int(fresh.ent[b0]), int(fresh.ent[b1])
        if e1 > e0:
            pos = fresh.pos[e0:e1] - lo
            vals = fresh_vals[e0:e1]
            _fold(acc_q[lo:hi], pos, vals, w_q)
            _fold(acc_u[lo:hi], pos, vals, w_u)
            support[lo:hi].index_fill_(0, pos, True)
    if debt is not None and acc_d is not None:
        e0, e1 = int(debt.ent[b0]), int(debt.ent[b1])
        if e1 > e0:
            pos = debt.pos[e0:e1] - lo
            _fold(acc_d[lo:hi], pos, debt.vals[e0:e1], w_d)
            support[lo:hi].index_fill_(0, pos, True)


class _RangeFolder:
    """K coordinate ranges, each served by its OWN single-thread executor:
    submissions for a range run strictly in submission (= sorted envelope)
    order, ranges never overlap, and `index_add_` releases the GIL, so the
    folds run in parallel while the main thread decodes the next packet and
    every coordinate still sees exactly the sequential add sequence."""

    def __init__(self, view: FragmentClassView, workers: int, buffers: tuple) -> None:
        self.ranges = coordinate_ranges(view, workers)
        self.buffers = buffers
        self.pools = [_mesh_threads.ThreadPoolExecutor(max_workers=1) for _ in self.ranges] if len(self.ranges) > 1 else []
        self.futures: list = []

    def fold(self, fresh, fresh_vals, w_q, w_u, debt, w_d) -> None:
        if not self.pools:
            for rng in self.ranges:
                _fold_range(self.buffers, rng, fresh, fresh_vals, w_q, w_u, debt, w_d)
            return
        for pool, rng in zip(self.pools, self.ranges):
            self.futures.append(pool.submit(_fold_range, self.buffers, rng, fresh, fresh_vals, w_q, w_u, debt, w_d))

    def finish(self) -> None:
        try:
            for fut in self.futures:
                fut.result()
        finally:
            self.futures = []
            for pool in self.pools:
                pool.shutdown(wait=True)
            self.pools = []


def _env_int(name: str) -> int:
    try:
        return int(os.environ.get(name, "0") or 0)
    except ValueError:
        return 0


def _fold_workers(cfg: SyncerConfig) -> int:
    k = int(cfg.fold_workers) or _env_int("MESH_TRUNK_FOLD_WORKERS")
    if k <= 0:
        k = int(torch.get_num_threads())
    return max(1, k)


def _decode_workers(cfg: SyncerConfig) -> int:
    k = int(cfg.decode_workers) or _env_int("MESH_TRUNK_DECODE_WORKERS")
    if k <= 0:
        k = min(4, int(torch.get_num_threads()))
    return max(1, k)


def _decode_pair(fresh_bytes: bytes, debt_bytes: bytes, view, cls: str, fragment_id: int, produced: int,
                 node_id: int, fresh_cid: str, debt_cid: str) -> tuple[SparseVec, SparseVec | None]:
    """Decode (and bind) one envelope's two lane frames; pure, runs in the
    prefetch pool."""
    fresh = decode_class_packet(
        fresh_bytes, view, cls_name=cls, binding=PacketBinding(fragment_id, produced, node_id, LANE_FRESH, fresh_cid),
    )
    debt = None
    if debt_bytes:
        debt = decode_class_packet(
            debt_bytes, view, cls_name=cls, binding=PacketBinding(fragment_id, produced, node_id, LANE_DEBT, debt_cid),
        )
    return fresh, debt


def stat_norm(t: torch.Tensor) -> float:
    """Telemetry-only norm (torch fp32 reduction; NOT used in the algebra)."""
    return float(torch.linalg.vector_norm(t.detach().float()).item())


def _lane_of(env: Any, cls_name: str):
    for lane in env.lanes:
        if lane.cls == cls_name:
            return lane
    return None


def _mass(sum_w: float, w_full: float, cfg: SyncerConfig, stats: dict) -> float:
    """mass = min(1, sum w / W_full). Fails CLOSED: a candidate merge without
    the roster constant raises; the other arms use mass = 1 and flag it."""
    if w_full > 0.0 and math.isfinite(w_full):
        return min(1.0, sum_w / float(w_full))
    if cfg.memory_mode == MEMORY_CANDIDATE:
        raise ValueError("candidate memory mode needs W_full > 0 (roster constant); refusing to fail open")
    stats["w_full_missing"] = 1.0
    logger.warning("merge: W_full unavailable, mass = 1 (memory_mode=%s)", cfg.memory_mode)
    return 1.0


_ROBUST_MODE_CODES = {"trimmed_mean": 1, "coord_median": 2}


def robust_rule_from_stats(stats: Mapping[str, Any], classes: Sequence[str]) -> dict[str, tuple[str, float, int, float]]:
    """The robust aggregation rule a record's statistics name per class (``<cls>.merge.robust.*``,
    written by ``merge_class`` when update guards selected one): cls -> (mode, trim fraction,
    minimum cohort, debt clip multiple). Empty when the round was a plain weighted mean."""
    names = {code: name for name, code in _ROBUST_MODE_CODES.items()}
    out: dict[str, tuple[str, float, int, float]] = {}
    for cls in classes:
        code = stats.get(f"{cls}.merge.robust.mode")
        if code is None:
            continue
        mode = names.get(int(float(code)))
        if mode is None:
            raise ValueError(f"record names an unknown aggregation rule for class {cls!r}")
        out[str(cls)] = (
            mode, float(stats[f"{cls}.merge.robust.trim_fraction"]),
            int(float(stats[f"{cls}.merge.robust.min_cohort"])), float(stats[f"{cls}.merge.robust.clip_mult"]),
        )
    return out


def merge_class(
    cohort: Any, cls: str, cfg: SyncerConfig, *, view: FragmentClassView | None = None,
    w_full: float = 0.0, version: int | None = None, update_guards: Any = None,
) -> MergeResult:
    """Section 4.1-4.2 for one class of one round.

    rda:  q_i = deq(fresh_i) (parameter space; zero packets dropped),
          Qbar = sum w q / sum w,  U = sum w phi(q) / sum w,  cons = ||U||,
          N = sum w n / sum w  (n_i = raw ||g_i|| for CONTROL / EF-ONLY, the
          sent ||q_i|| otherwise; clipped by the OFFLINE rms bound),
          F = phi(U) * N * min(1, A_max(v) * cons)   (|A_rda| >= min_cohort; validated rule)
            = Qbar                                    (|A_rda| <  min_cohort)
            = 0, cancelled                            (||Qbar|| == 0 or cons <= eps)
          DD-PLAIN: uncapped RDA, F = phi(U) * N.
    avg:  F = Qbar (DD "Avg for the embedding").
    Dd = sum w deq(debt) / sum w over every admitted envelope (plain).
    mass = min(1, sum_{A_rda} w / W_full); rho over envelopes with g_norm > 0
    (NaN when none); density = the weight-majority over A_rda.
    `version` is the version being PRODUCED (one-based, = cohort.version + 1
    by default): the A_max ramp key and the packets' `boundary_index`.
    A frame that fails to bind sets `binding_error` (F = 0) so the round
    halts at publish with every disposition rejected.
    """
    cfg.validate()
    if cls not in CLASSES:
        raise ValueError(f"unknown merge class {cls!r}")
    produced = int(cohort.version) + 1 if version is None else int(version)
    radial = cfg.effective_radial_target()
    envs = sorted(cohort.envelopes, key=lambda e: int(e.node_id))
    weights = cohort.weights or {}
    fragment_id = int(cohort.fragment_id)
    evidence = rda_evidence(cohort, cfg)
    # the syncer's own assumption for this class (telemetry / fallback only)
    step_assumed = max(0, produced) * int(cfg.H)
    density_assumed = cfg.sensitive_density_at_step(step_assumed) if cls == CLS_AVG else cfg.density_at_step(step_assumed)
    # the wire-reported (envelope) density is the rda fresh density
    density_reported = majority_density(evidence, density_assumed if cls == CLS_RDA else 0.0)
    dens_w: dict[float, float] = {}   # ACTUAL per-class density from the decoded frames, weight-majority
    stats: dict[str, Any] = {}

    acc_q: torch.Tensor | None = None
    acc_u: torch.Tensor | None = None
    acc_d: torch.Tensor | None = None
    support: torch.Tensor | None = None
    folder: _RangeFolder | None = None
    sum_w_all = 0.0
    sum_w_nz = 0.0
    sum_wn = 0.0
    sum_we = 0.0
    sum_wg = 0.0
    n_admitted = 0
    n_nonzero = 0
    n_used: dict[str, float] = {}
    rows: list[dict] = []
    binding_error = ""
    workers = _fold_workers(cfg)
    debt_ignored = 0
    streaming_pkts = hasattr(cohort.packets, "has_entry") and hasattr(cohort.packets, "fetch")
    # admitted (envelope, lane, weight, frames_or_flag) in canonical order; zero weights are recorded, not folded
    queue: list[tuple[Any, Any, float, Any, Any]] = []
    for env in envs:
        lane = _lane_of(env, cls)
        if lane is None:
            continue
        if streaming_pkts:
            if not cohort.packets.has_entry(env.offer_id, cls):
                continue
            w = _weight_of(env, weights, cfg)
            if not (math.isfinite(w) and w > 0.0):
                rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "weight": w, "dropped": "zero_weight"})
                continue
            has_debt = bool(cohort.packets.has_debt(env.offer_id, cls))
            if has_debt and not cfg.debt_lane:
                debt_ignored += 1
                has_debt = False
            queue.append((env, lane, w, None, has_debt))
        else:
            pair = cohort.packets.get((env.offer_id, cls)) if hasattr(cohort.packets, "get") else None
            if pair is None:
                continue
            w = _weight_of(env, weights, cfg)
            if not (math.isfinite(w) and w > 0.0):
                rows.append({"offer_id": env.offer_id, "node_id": int(env.node_id), "weight": w, "dropped": "zero_weight"})
                continue
            debt_bytes = pair[1]
            if debt_bytes and not cfg.debt_lane:
                debt_ignored += 1   # single-lane arm: never folded, the box re-credits it in full (s_debt = 0)
                debt_bytes = b""
            queue.append((env, lane, w, pair[0], debt_bytes))
    guard_clip_scales: dict[str, float] = {}
    guard_ramp_rounds: dict[str, int] = {}
    guard_rep_scales: dict[str, float] = {}
    # Sealed update_guards.debt_weight_unattested_ppm: offer id -> parts per million kept of its DEBT lane
    # in this class. From the guards' plan in a live round, from the record's statistics in a replay
    # (`<cls>.merge.guard.debtw.<node>`, carried by the cohort). Empty: every debt lane folds whole.
    guard_debt_ppm: dict[str, int] = {}
    guard_zero_ruled: frozenset[str] = frozenset()   # sealed update_guards.zero_fresh_guarded (else empty)
    # A replay of a guarded round: the cohort size and weight behind `mass` that the live merge used for
    # this class (it counted the whole cohort before the guards; the record's accepted rows are the
    # cohort after them). Pinned in the record's statistics; None for every other cohort.
    pinned_evidence = None
    _robust_mode = ""
    _robust_trim_f = 0.20
    _robust_min_k = 5
    _robust_clip_m = 3.0
    if update_guards is not None:
        gplan = update_guards.prepare_class_merge(
            cohort, cls, cfg, view=view, version=produced,
            queue=queue, streaming_pkts=streaming_pkts,
        )
        queue = gplan.kept_queue
        guard_clip_scales = dict(gplan.clip_scales)
        guard_ramp_rounds = dict(getattr(gplan, "ramp_rounds", None) or {})
        guard_rep_scales = dict(getattr(gplan, "rep_scales", None) or {})
        guard_debt_ppm = {str(oid): int(ppm) for oid, ppm in (getattr(gplan, "debt_ppm", None) or {}).items()}
        guard_zero_ruled = frozenset(getattr(gplan, "zero_ruled", None) or ())
        # Marked: a learner the guards rejected is not a contributor of the published blob (publish.py
        # `_contributors`); a replay, which has the accepted rows only, could not list it.
        rows.extend({**dict(r), "guard_rejected": True} for r in gplan.rejected_rows)
        stats.update(gplan.guard_stats)
        if gplan.binding_error:
            binding_error = gplan.binding_error
            queue = []
        if (
            update_guards.policy.aggregation_mode in ("trimmed_mean", "coord_median")
            and len(queue) >= int(update_guards.policy.robust_min_cohort)
        ):
            _robust_mode = str(update_guards.policy.aggregation_mode)
            _robust_trim_f = float(update_guards.policy.trim_fraction)
            _robust_min_k = int(update_guards.policy.robust_min_cohort)
            _robust_clip_m = float(update_guards.policy.norm_clip_mult)
            # The aggregation rule is part of the round: recorded so that a replay (which has no
            # guard engine) folds the same offers by the same rule.
            stats["robust.mode"] = float(_ROBUST_MODE_CODES[_robust_mode])
            stats["robust.trim_fraction"] = float(_robust_trim_f)
            stats["robust.min_cohort"] = float(_robust_min_k)
            stats["robust.clip_mult"] = float(_robust_clip_m)
    else:
        _replay_robust = getattr(cohort, "robust", None)
        if isinstance(_replay_robust, Mapping) and cls in _replay_robust:
            _robust_mode, _robust_trim_f, _robust_min_k, _robust_clip_m = _replay_robust[cls]
        _replay_clips = getattr(cohort, "clip_scales", None)
        if isinstance(_replay_clips, Mapping):
            guard_clip_scales = {str(oid): float(sc) for (oid, c_name), sc in _replay_clips.items() if c_name == cls}
        _replay_debt = getattr(cohort, "debt_ppm", None)
        if isinstance(_replay_debt, Mapping):
            guard_debt_ppm = {str(oid): int(ppm) for (oid, c_name), ppm in _replay_debt.items() if c_name == cls}
        _replay_ev = getattr(cohort, "guard_evidence", None)
        if isinstance(_replay_ev, Mapping):
            pinned_evidence = _replay_ev.get(cls)
        _replay_cw = getattr(cohort, "class_weights", None)
        if isinstance(_replay_cw, Mapping) and _replay_cw:
            queue = [
                (e, ln, float(_replay_cw.get((e.offer_id, cls), w_q)), fb_q, db_q)
                for (e, ln, w_q, fb_q, db_q) in queue
            ]
    class _PacketFetchError(Exception):
        pass

    def _fetch_streaming_with_retry(offer_id: str, cls_name: str, *, attempts: int = 3, backoff_s: float = 0.05):
        last_exc: Exception | None = None
        for attempt in range(max(1, int(attempts))):
            try:
                return cohort.packets.fetch(offer_id, cls_name)
            except (PacketBindingError, wire.CsrdaWireError):
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(backoff_s * (attempt + 1))
        raise _PacketFetchError(f"{type(last_exc).__name__}: {last_exc}") from last_exc

    any_debt = any(bool(item[4]) for item in queue)
    if view is None and queue:
        if streaming_pkts:
            for q_item in queue:
                try:
                    first_fb, _ = _fetch_streaming_with_retry(q_item[0].offer_id, cls)
                    view = _view_from_contribution(wire.decode_contribution(bytes(first_fb)), cls)
                    break
                except _PacketFetchError:
                    continue
        else:
            view = _view_from_contribution(wire.decode_contribution(bytes(queue[0][3])), cls)
    t_merge_start = time.monotonic()
    fetch_s_total = 0.0
    decode_s_total = 0.0
    fold_s_total = 0.0
    _used_native_merge = False
    aux_stats: dict[str, Any] = {}
    if queue and view is not None and not _robust_mode and not guard_clip_scales and not guard_debt_ppm:
        from mesh.native import native_kernels_enabled
        if native_kernels_enabled(kernel="trunk_merge"):
            from mesh.native.trunk_merge import run_native_merge_loop
            _nat = run_native_merge_loop(
                queue=queue, view=view, cls=cls, fragment_id=fragment_id, produced=produced,
                any_debt=any_debt, cfg=cfg, radial=radial, radial_raw=RADIAL_RAW,
                fresh_sem_hashes=tuple(lane_semantic_hashes(cls, "fresh")),
                debt_sem_hashes=tuple(lane_semantic_hashes(cls, "debt")),
                workers=workers,
                streaming_fetch=_fetch_streaming_with_retry if streaming_pkts else None,
            )
            if _nat is not None:
                acc_q, acc_u, acc_d, support = _nat["acc_q"], _nat["acc_u"], _nat["acc_d"], _nat["support"]
                rows.extend(_nat["rows"])
                n_used.update(_nat["n_used"])
                dens_w.update(_nat["dens_w"])
                sum_w_all, sum_w_nz, sum_wn = _nat["sum_w_all"], _nat["sum_w_nz"], _nat["sum_wn"]
                sum_we, sum_wg = _nat["sum_we"], _nat["sum_wg"]
                n_admitted, n_nonzero = _nat["n_admitted"], _nat["n_nonzero"]
                # Keep native-only guard telemetry BESIDE stats (never inside committed record stats)
                aux_stats["native_median_norm"] = float(_nat["median_norm"])
                fold_s_total = max(0.0, time.monotonic() - t_merge_start)
                _used_native_merge = True
                queue = []
    n_decode = min(_decode_workers(cfg), max(1, len(queue)))
    decode_pool = _mesh_threads.ThreadPoolExecutor(max_workers=n_decode) if (not _used_native_merge and n_decode > 1 and len(queue) > 1) else None
    prefetch = n_decode + 1
    futures: list = []

    def _fetch_and_decode(env, lane, fb_or_none, db_or_flag):
        t_f0 = time.monotonic()
        if streaming_pkts:
            fb, db = _fetch_streaming_with_retry(env.offer_id, cls)
            if not db_or_flag:
                db = b""
        else:
            fb, db = fb_or_none, db_or_flag
        t_f1 = time.monotonic()
        decoded = _decode_pair(
            fb, db, view, cls, fragment_id, produced, int(env.node_id),
            str(lane.fresh_cid), str(lane.debt_cid),
        )
        t_f2 = time.monotonic()
        return decoded[0], decoded[1], (t_f1 - t_f0), (t_f2 - t_f1)

    def _submit(i: int):
        env, lane, _w, fb_or_none, db_or_flag = queue[i]
        if decode_pool is None:
            return None
        return decode_pool.submit(_fetch_and_decode, env, lane, fb_or_none, db_or_flag)

    fetch_failed = 0
    _rob_q: list[tuple[np.ndarray, np.ndarray, float]] = []
    _rob_u: list[tuple[np.ndarray, np.ndarray, float]] = []
    _rob_d: list[tuple[np.ndarray, np.ndarray, float]] = []
    _rob_n: list[float] = []
    try:
        for i in range(min(prefetch, len(queue))):
            futures.append(_submit(i))
        for i, (env, lane, w, fb_or_none, db_or_flag) in enumerate(queue):
            fut = futures[i]
            if i + prefetch < len(queue):
                futures.append(_submit(i + prefetch))
            try:
                if fut is None:
                    fresh, debt, dt_fetch, dt_dec = _fetch_and_decode(env, lane, fb_or_none, db_or_flag)
                else:
                    fresh, debt, dt_fetch, dt_dec = fut.result()
                    futures[i] = None
                fetch_s_total += dt_fetch
                decode_s_total += dt_dec
            except _PacketFetchError as exc:
                fetch_failed += 1
                logger.error(
                    "merge %s: packet fetch failed for offer %s after bounded retries (%s); "
                    "closing round without offer",
                    cls, env.offer_id, exc,
                )
                rows.append({
                    "offer_id": env.offer_id, "node_id": int(env.node_id),
                    "incarnation": int(env.incarnation), "weight": w,
                    "dropped": "fetch_failed",
                })
                continue
            except (PacketBindingError, wire.CsrdaWireError) as exc:
                binding_error = f"{env.offer_id}:{exc}"
                logger.error("merge %s: packet binding failed for offer %s: %s", cls, env.offer_id, exc)
                break
            if acc_q is None:
                acc_q = torch.zeros(view.numel, dtype=torch.float32)
                acc_u = torch.zeros(view.numel, dtype=torch.float32)
                acc_d = torch.zeros(view.numel, dtype=torch.float32) if any_debt else None
                support = torch.zeros(view.numel, dtype=torch.bool)
                folder = _RangeFolder(view, workers, (acc_q, acc_u, acc_d, support)) if not _robust_mode else None
            assert acc_u is not None and support is not None
            n_admitted += 1
            sum_w_all += w
            g_norm = float(lane.g_norm)
            e_norm = float(lane.e_norm)
            if g_norm > 0.0:
                sum_we += w * e_norm
                sum_wg += w * g_norm
            vals = fresh.vals
            _cs = float(guard_clip_scales.get(env.offer_id, 1.0))
            if view.is_unit_domain:
                vals = vals * np.float32(g_norm)   # parameter space, once per packet
            elif _cs < 1.0 - 1e-9:
                vals = vals * np.float32(_cs)
            sent = f64_norm(vals) if fresh.nnz else 0.0   # from the packet values, no dense pass
            if debt is not None and not debt.nnz:
                debt = None
            if debt is not None and env.offer_id in guard_debt_ppm:
                # the debt-lane cap: this lane's values times ppm / 1e6 (one fp32 multiply each), then folded
                # at the contributor's own weight like any other; at 0 the lane is not merged at all
                _dppm = int(guard_debt_ppm[env.offer_id])
                if _dppm <= 0:
                    debt = None
                elif _dppm < 1_000_000:
                    debt = dc_replace(debt, vals=debt.vals * np.float32(_dppm / 1_000_000.0))
            row = {
                "offer_id": env.offer_id, "node_id": int(env.node_id), "incarnation": int(env.incarnation),
                "weight": w, "g_norm": g_norm, "e_norm": e_norm, "sent_norm": sent, "c_tokens": int(env.c_tokens),
                "c_steps": int(env.c_steps),
            }
            if (not view.is_unit_domain) and _cs < 1.0 - 1e-9:
                row["guard_clip_scale"] = _cs
            if not (sent > 0.0) or not math.isfinite(sent):
                n_used[env.offer_id] = 0.0
                row["n_used"] = 0.0
                row["dropped"] = "zero_packet" if sent == 0.0 else "nonfinite"
                rows.append(row)
                if debt is not None:
                    if folder is not None:
                        folder.fold(None, None, 0.0, 0.0, debt, w)   # its debt still folds
                    elif _robust_mode:
                        dp = debt.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(debt.pos, torch.Tensor) else np.asarray(debt.pos, dtype=np.int64)
                        dv = debt.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(debt.vals, torch.Tensor) else np.asarray(debt.vals, dtype=np.float32)
                        _rob_d.append((dp, dv, w))
                continue
            n_i = g_norm if radial == RADIAL_RAW else sent
            if math.isfinite(cfg.rms_clip):
                n_i = min(n_i, float(cfg.rms_clip) * math.sqrt(float(view.class_numel)))
            n_used[env.offer_id] = float(n_i)
            row["n_used"] = float(n_i)
            rows.append(row)
            n_nonzero += 1
            sum_w_nz += w
            sum_wn += w * n_i
            dens_w[float(fresh.density)] = dens_w.get(float(fresh.density), 0.0) + w
            # Qbar gets w * q_i, U gets (w / ||q_i||) * q_i = w * phi(q_i): one packet read, two scalings
            t_fold0 = time.monotonic()
            if folder is not None:
                folder.fold(fresh, vals, w, w / sent, debt, w)
            else:
                fp = fresh.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos, dtype=np.int64)
                fv = vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(vals, torch.Tensor) else np.asarray(vals, dtype=np.float32)
                _rob_q.append((fp, fv, w))
                _rob_u.append((fp, (fv * np.float32(1.0 / sent)).astype(np.float32), w))
                _rob_n.append(float(n_i))
                support[torch.from_numpy(fp)] = True
                if debt is not None:
                    dp = debt.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(debt.pos, torch.Tensor) else np.asarray(debt.pos, dtype=np.int64)
                    dv = debt.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(debt.vals, torch.Tensor) else np.asarray(debt.vals, dtype=np.float32)
                    _rob_d.append((dp, dv, w))
            fold_s_total += time.monotonic() - t_fold0
    finally:
        if folder is not None:
            t_fin0 = time.monotonic()
            folder.finish()
            fold_s_total += time.monotonic() - t_fin0
        if decode_pool is not None:
            decode_pool.shutdown(wait=True, cancel_futures=True)

    if guard_ramp_rounds or guard_rep_scales or guard_zero_ruled:
        # For the record (syncer `_rows`): what the guards' weight rule read from this home's own state.
        for _g_row in rows:
            _g_oid = _g_row.get("offer_id")
            if _g_row.get("dropped") == "zero_packet" and _g_oid in guard_zero_ruled and not _g_row.get("guard_rejected"):
                # an all-zero fresh packet the weight rule ran over (sealed zero_fresh_guarded): its
                # weight and pins are recorded like a kept offer's, or no replay could fold its debt lane
                _g_row["guard_zero_ruled"] = True
            elif _g_row.get("dropped") or _g_row.get("guard_rejected"):
                continue
            if _g_oid in guard_ramp_rounds:
                _g_row["guard_ramp_rounds"] = int(guard_ramp_rounds[_g_oid])
            if _g_oid in guard_rep_scales:
                _g_row["guard_rep_scale"] = float(guard_rep_scales[_g_oid])
    # |A_rda|: decoded for the rda class, the g_norm proxy for the others
    if cls == CLS_RDA:
        n_rda, sum_w_rda = n_nonzero, sum_w_nz
        if not binding_error and (n_rda != len(evidence)):
            stats["a_rda_proxy_mismatch"] = float(abs(n_rda - len(evidence)))
            logger.warning("merge rda: decoded |A_rda| %d != g_norm proxy %d", n_rda, len(evidence))
    else:
        n_rda, sum_w_rda = len(evidence), float(sum(w for w, _d in evidence.values()))
        if pinned_evidence is not None:
            n_rda, sum_w_rda = int(pinned_evidence[0]), float(pinned_evidence[1])
    mass = _mass(sum_w_rda, float(w_full), cfg, stats)
    rho = (sum_we / sum_wg) if sum_wg > 0.0 else math.nan
    amp_max = cfg.rda_amp_at(produced)
    numel = int(view.numel) if view is not None else 0
    # The r0 stage key is the density this class's frames were ACTUALLY encoded
    # at (weight-majority, ties -> lower), never another class's or the
    # syncer's assumption (review r-final #12); mismatches are flagged.
    if dens_w:
        density = sorted(dens_w.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    else:
        density = density_reported if (cls == CLS_RDA and density_reported > 0.0) else density_assumed
    density_mismatch = 0.0
    if dens_w and cls == CLS_RDA and density_reported > 0.0 and abs(density_reported - density) > 1e-6:
        density_mismatch = 1.0
        logger.warning("merge %s: frames encoded at density %.4g but envelopes report %.4g", cls, density, density_reported)
    assumed_mismatch = 1.0 if (dens_w and abs(density_assumed - density) > 1e-6) else 0.0
    if assumed_mismatch:
        logger.warning("merge %s: frames encoded at density %.4g, syncer schedule assumes %.4g", cls, density, density_assumed)
    stats.update({
        "n_admitted": n_admitted, "n_nonzero": n_nonzero, "n_rda": n_rda, "density": density, "mass": mass,
        "density_reported": density_reported, "density_assumed": density_assumed, "density_mismatch": density_mismatch,
        "density_assumed_mismatch": assumed_mismatch,
        "amp_max": amp_max, "sum_w": sum_w_all, "sum_w_rda": sum_w_rda, "rho_defined": 0.0 if math.isnan(rho) else 1.0,
        "radial_sent": 1.0 if radial == RADIAL_SENT else 0.0, "debt_ignored": float(debt_ignored),
        "merge_mean": 1.0 if cfg.merge_rule == "mean" else 0.0,
        **({"fetch_failed": float(fetch_failed)} if fetch_failed > 0 else {}),
    })

    if binding_error or acc_q is None or n_nonzero == 0:
        zeros = torch.zeros(numel, dtype=torch.float32)
        dd = torch.zeros(numel, dtype=torch.float32)
        if not binding_error and acc_d is not None and sum_w_all > 0.0:
            dd = acc_d.mul_(np.float32(1.0 / sum_w_all))
        if binding_error:
            stats["binding_error"] = 1.0
        return MergeResult(
            cls=cls, F=zeros, Dd=dd, Qbar=zeros.clone(), cons=0.0, N=0.0, amp=0.0, mass=mass, rho=rho,
            n_admitted=n_admitted, n_nonzero=0 if binding_error else n_nonzero, n_rda=n_rda, density=density,
            n_used=n_used, sum_w=sum_w_all, sum_w_nonzero=sum_w_nz, sum_w_rda=sum_w_rda, Dd_norm=(f64_norm(dd) if cfg.outer_arithmetic >= 1 else stat_norm(dd)),
            radial_target=radial, amp_max=amp_max, version=produced, is_zero=True, cancelled=False,
            binding_error=binding_error,
            support=support if support is not None else torch.zeros(numel, dtype=torch.bool),
            rows=tuple(rows), stats=stats,
            phase_timings={
                "fetch_s": fetch_s_total, "decode_s": decode_s_total, "fold_s": fold_s_total,
                "merge_total_s": max(0.0, time.monotonic() - t_merge_start),
            },
            aux_stats=aux_stats,
        )

    if _robust_mode and _rob_q:
        from mesh.guards.robust_agg import aggregate_sparse_robust
        t_rob0 = time.monotonic()
        qbar_np, _ = aggregate_sparse_robust(
            _rob_q, numel=numel, mode=_robust_mode, trim_fraction=_robust_trim_f,
            robust_min_cohort=_robust_min_k, norm_clip_mult=None, workers=workers,
        )
        qbar = torch.from_numpy(qbar_np)
        u_np, _ = aggregate_sparse_robust(
            _rob_u, numel=numel, mode=_robust_mode, trim_fraction=_robust_trim_f,
            robust_min_cohort=_robust_min_k, norm_clip_mult=None, workers=workers,
        )
        u = torch.from_numpy(u_np)
        if _rob_d:
            dd_np, _ = aggregate_sparse_robust(
                _rob_d, numel=numel, mode=_robust_mode, trim_fraction=_robust_trim_f,
                robust_min_cohort=_robust_min_k, norm_clip_mult=_robust_clip_m, workers=workers,
            )
            acc_d = torch.from_numpy(dd_np) * np.float32(sum_w_all)
        n_arr = np.asarray(_rob_n, dtype=np.float64)
        if _robust_mode == "coord_median":
            n_mean = float(np.median(n_arr))
        else:
            t_n = int(math.floor(_robust_trim_f * n_arr.size))
            s_arr = np.sort(n_arr)
            n_mean = float(np.mean(s_arr[t_n : n_arr.size - t_n])) if 2 * t_n < n_arr.size else float(np.median(n_arr))
        fold_s_total += time.monotonic() - t_rob0
    else:
        inv = np.float32(1.0 / sum_w_nz)
        qbar = acc_q.mul_(inv)
        u = acc_u.mul_(inv)
        n_mean = sum_wn / sum_w_nz
    cons = f64_norm(u)                      # algebraic: fixed-order f64
    # ||Qbar|| enters the algebra only under the "qbar" flip (and the exact
    # zero test, which any norm answers exactly); elsewhere it is telemetry
    qbar_norm = f64_norm(qbar) if (cfg.rda_cap_ref == "qbar" or cfg.outer_arithmetic >= 1) else stat_norm(qbar)
    cancelled = False
    if cls == CLS_AVG or cfg.merge_rule == "mean":
        # DD "Avg" for the embedding; MESH_TRUNK_RDA=mean: the plain weighted mean for rda too
        f = qbar
        amp = 1.0 if qbar_norm > 0.0 else 0.0
        cancelled = qbar_norm == 0.0
        del u
    elif n_rda < cfg.min_cohort:
        # |A_rda| < min_cohort: no consensus exists, plain weighted mean
        f = qbar
        amp = 1.0 if qbar_norm > 0.0 else 0.0
        cancelled = qbar_norm == 0.0
        del u
    elif cons <= _CONS_EPS and qbar_norm > 0.0 and cfg.memory_mode == MEMORY_CANDIDATE:
        # Direction cancellation need not cancel the magnitude-weighted mean.
        # Preserve that communicated mean when a normalized consensus direction
        # cannot be formed; true zero means remain valid zero updates below.
        f = qbar
        amp = 1.0
        stats['direction_cancelled_mean_fallback'] = 1.0
        del u
    elif qbar_norm == 0.0 or cons <= _CONS_EPS:
        f = torch.zeros(numel, dtype=torch.float32)
        amp = 0.0
        cancelled = True
        del u
    else:
        if cfg.memory_mode == MEMORY_DD_PLAIN:
            radius = n_mean  # uncapped DD RDA
        elif cfg.rda_cap_ref == "qbar":
            radius = min(n_mean, amp_max * qbar_norm)  # wave-2 flip
        else:
            radius = n_mean * min(1.0, amp_max * cons)  # validated consumer (default)
        f = u.mul_(np.float32(radius / cons))
        amp = radius / qbar_norm
    if amp > 0.0 and f is not qbar:
        f_norm = radius  # analytic: ||phi(U) * radius|| (fp32 scale rounding ~6e-8 relative)
    else:
        f_norm = f64_norm(f)
    if acc_d is not None and sum_w_all > 0.0:
        dd = acc_d.mul_(np.float32(1.0 / sum_w_all))
    else:
        dd = torch.zeros(numel, dtype=torch.float32)
    stats.update({
        "cons": cons, "N": n_mean, "qbar_norm": qbar_norm, "F_norm": f_norm, "amp": amp,
        "radial_excess": f_norm - qbar_norm, "support_nnz": int(support.sum().item()),
        "cancelled": 1.0 if cancelled else 0.0,
    })
    return MergeResult(
        cls=cls, F=f, Dd=dd, Qbar=qbar, cons=cons, N=n_mean, amp=amp, mass=mass, rho=rho,
        n_admitted=n_admitted, n_nonzero=n_nonzero, n_rda=n_rda, density=density, n_used=n_used, sum_w=sum_w_all,
        sum_w_nonzero=sum_w_nz, sum_w_rda=sum_w_rda, qbar_norm=qbar_norm, F_norm=f_norm, Dd_norm=(f64_norm(dd) if cfg.outer_arithmetic >= 1 else stat_norm(dd)),
        radial_excess=f_norm - qbar_norm, amp_max=amp_max, radial_target=radial, version=produced,
        is_zero=(f_norm == 0.0 and stats["support_nnz"] == 0), cancelled=cancelled, support=support,
        rows=tuple(rows), stats=stats,
        phase_timings={
            "fetch_s": fetch_s_total, "decode_s": decode_s_total, "fold_s": fold_s_total,
            "merge_total_s": max(0.0, time.monotonic() - t_merge_start),
        },
        aux_stats=aux_stats,
    )


def sparse_vec_lane_stats(fresh: SparseVec, debt: SparseVec | None, view: FragmentClassView) -> dict[str, float]:
    """Compute canonical lane stats directly from decoded ``SparseVec`` frames
    (eliminating a second CSRC decode at intake)."""
    numel = int(view.class_numel)
    if fresh.nnz:
        fv = fresh.vals.detach().cpu().numpy().astype(np.float64, copy=False)
        finite = bool(np.all(np.isfinite(fv)))
        sq = float(np.sum(fv * fv, dtype=np.float64)) if finite else float("nan")
        max_abs = float(np.max(np.abs(fv))) if finite else float("nan")
    else:
        finite = True
        sq = 0.0
        max_abs = 0.0
    norm = math.sqrt(sq) if (finite and sq >= 0.0) else float("nan")
    rms = math.sqrt(sq / float(numel)) if (finite and numel > 0 and sq >= 0.0) else (0.0 if finite else float("nan"))
    if debt is not None and debt.nnz:
        dv = debt.vals.detach().cpu().numpy().astype(np.float64, copy=False)
        d_fin = bool(np.all(np.isfinite(dv)))
        finite = finite and d_fin
        if d_fin:
            max_abs = max(max_abs, float(np.max(np.abs(dv))))
        else:
            max_abs = float("nan")
    return {
        "finite": finite,
        "rms": rms,
        "max_abs": max_abs,
        "norm": norm,
        "numel": float(numel),
    }


class _StreamingPacketStore:
    """Zero-RAM-packet store backing canonical-order streaming merge.

    - When ``blob_fetcher`` (e.g. ``RelaySyncerTransport.fetch_blob``) is given,
      stores ONLY ``(fresh_cid, debt_cid)`` in RAM (0 packet bytes in RAM, 0 extra
      bytes on disk) and streams packets on demand in canonical ``node_id`` order.
    - Otherwise (standalone / in-memory transport), spools raw packet bytes to an
      unlinked ``tempfile.TemporaryFile`` on disk, keeping ONLY ``(offset, flen, dlen)``
      in RAM (0 packet bytes in RAM) and unlinking automatically on ``close()``.
    """

    def __init__(self, blob_fetcher: Callable[[str], bytes] | None = None, *, max_spool_bytes: int | None = None) -> None:
        self._blob_fetcher = blob_fetcher
        if max_spool_bytes is None:
            raw_cap = os.environ.get("MESH_TRUNK_ROUND_SPOOL_MAX_BYTES", str(512 * 1024 * 1024))
            try:
                max_spool_bytes = max(0, int(raw_cap or 0))
            except Exception:
                max_spool_bytes = 512 * 1024 * 1024
        self._max_spool_bytes: int = int(max_spool_bytes)
        self._lock = threading.Lock()
        self._cids: dict[tuple[str, str], tuple[str, str]] = {}
        self._offsets: dict[tuple[str, str], tuple[int, int, int]] = {}
        self._spool: Any = None
        self._spool_pos: int = 0

    def _ensure_spool(self):
        if self._spool is None:
            import tempfile
            self._spool = tempfile.TemporaryFile(prefix="trunk_fold_")
            self._spool_pos = 0
        return self._spool

    def put_bytes(
        self,
        offer_id: str,
        cls: str,
        fresh_cid: str,
        debt_cid: str,
        fresh_bytes: bytes,
        debt_bytes: bytes = b"",
    ) -> None:
        key = (str(offer_id), str(cls))
        fb = bytes(fresh_bytes or b"")
        db = bytes(debt_bytes or b"")
        with self._lock:
            # Prefer local unlinked temp-file spooling whenever intake already streamed
            # the packet bytes and the bounded spool cap permits (O(1) RAM, ZERO redundant
            # gRPC fetch_blob calls at close that would otherwise contend on relay SQLite
            # lock under 512-1024 live learners). Fall back to blob_fetcher when bytes
            # were omitted or the per-round spool cap is exceeded.
            need_bytes = len(fb) + len(db)
            can_spool = bool(fb) and (
                self._blob_fetcher is None
                or (self._max_spool_bytes > 0 and self._spool_pos + need_bytes <= self._max_spool_bytes)
            )
            if not can_spool and self._blob_fetcher is not None and fresh_cid:
                self._cids[key] = (str(fresh_cid), str(debt_cid or ""))
                return
            fh = self._ensure_spool()
            off = self._spool_pos
            fh.seek(off)
            fh.write(fb)
            if db:
                fh.write(db)
            self._spool_pos = off + need_bytes
            self._offsets[key] = (off, len(fb), len(db))

    def has_entry(self, offer_id: str, cls: str) -> bool:
        key = (str(offer_id), str(cls))
        return key in self._cids or key in self._offsets

    def __contains__(self, key: object) -> bool:
        if isinstance(key, tuple) and len(key) == 2:
            return self.has_entry(str(key[0]), str(key[1]))
        return False

    def has_debt(self, offer_id: str, cls: str) -> bool:
        key = (str(offer_id), str(cls))
        cids = self._cids.get(key)
        if cids is not None:
            return bool(cids[1])
        off = self._offsets.get(key)
        if off is not None:
            return off[2] > 0
        return False

    def fetch(self, offer_id: str, cls: str) -> tuple[bytes, bytes]:
        key = (str(offer_id), str(cls))
        cids = self._cids.get(key)
        if cids is not None:
            assert self._blob_fetcher is not None
            fb = self._blob_fetcher(cids[0])
            db = self._blob_fetcher(cids[1]) if cids[1] else b""
            return fb, db
        with self._lock:
            off, flen, dlen = self._offsets[key]
            assert self._spool is not None
            self._spool.seek(off)
            fb = self._spool.read(flen)
            db = self._spool.read(dlen) if dlen else b""
            return fb, db

    def drop_offer(self, offer_id: str) -> None:
        """Drop all stored entries for an evicted offer id."""
        oid = str(offer_id)
        with self._lock:
            for k in [k for k in self._cids if k[0] == oid]:
                self._cids.pop(k, None)
            for k in [k for k in self._offsets if k[0] == oid]:
                self._offsets.pop(k, None)

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if getattr(self, "_spool", None) is not None:
                try:
                    self._spool.close()
                except Exception:
                    pass
                self._spool = None
            if hasattr(self, "_offsets"):
                self._offsets.clear()
            if hasattr(self, "_cids"):
                self._cids.clear()

    def __del__(self) -> None:
        self.close()


class _StreamingCohort:
    """Minimal Cohort-compatible view passed to canonical ``merge_class``."""

    # clip_scales / class_weights: set only by a REPLAY of a guarded round (the record's per-offer,
    # per-class guard_clip_scale and guard_weight), read by merge_class exactly as on a replayed
    # Cohort; unset (absent) on every live round.
    __slots__ = ("fragment_id", "version", "envelopes", "packets", "weights", "owners", "clip_scales", "class_weights", "robust")

    def __init__(self, fragment_id: int, version: int, envelopes: Sequence[Any], packets: _StreamingPacketStore, weights: Mapping[str, float]):
        self.fragment_id = int(fragment_id)
        self.version = int(version)
        self.envelopes = tuple(envelopes)
        self.packets = packets
        self.weights = weights
        self.owners = len(self.envelopes)


class IncrementalClassAccumulator:
    """Canonical-order, zero-RAM-packet streaming accumulator for one class of one round.

    Guarantees by construction:
      1. **100% arrival-order independent and bit-identical to base ``merge_class``
         (commit 589306942)**: packets are never accumulated in arrival order; at
         ``finalize`` they are streamed in canonical ``node_id`` order through the
         exact ``float32`` ``merge_class`` reduction.
      2. **O(1) RAM in N**: zero raw packet bytes and zero dense accumulator buffers
         are held in RAM while a round is open; at round close, only the ONE closing
         fragment allocates ``float32`` accumulators (``9 * numel`` bytes without debt,
         ``13 * numel`` bytes with debt — 0.50 to 0.73 GiB at 56.25M params), freed
         immediately on return.
    """

    def __init__(
        self,
        cls: str,
        cfg: SyncerConfig,
        view: FragmentClassView,
        *,
        fragment_id: int,
        produced: int,
        packet_store: _StreamingPacketStore | None = None,
        blob_fetcher: Callable[[str], bytes] | None = None,
    ) -> None:
        if cls not in CLASSES:
            raise ValueError(f"unknown merge class {cls!r}")
        cfg.validate()
        self.cls = cls
        self.cfg = cfg
        self.view = view
        self.fragment_id = int(fragment_id)
        self.produced = int(produced)
        self.radial = cfg.effective_radial_target()
        self._owns_store = packet_store is None
        self._store = packet_store if packet_store is not None else _StreamingPacketStore(blob_fetcher=blob_fetcher)
        self._envelopes: dict[str, Any] = {}
        self._weights: dict[str, float] = {}
        self._any_debt: bool = False
        self.n_admitted: int = 0
        self.n_used: dict[str, float] = {}
        self.binding_error: str = ""

    def peak_merge_bytes(self) -> int:
        """Peak dense accumulator bytes allocated transiently during ``finalize``."""
        if self.n_admitted <= 0:
            return 0
        n = int(self.view.numel)
        # float32 acc_q (4B) + float32 acc_u (4B) + bool support (1B) [+ float32 acc_d (4B) if debt]
        per_elem = 9 + (4 if self._any_debt else 0)
        return n * per_elem

    def memory_bytes(self) -> int:
        """Peak merge-buffer footprint for this class (0 dense bytes held while open)."""
        return self.peak_merge_bytes()

    def fold_bytes(
        self,
        env: Any,
        lane: Any,
        weight: float,
        fresh_bytes: bytes,
        debt_bytes: bytes = b"",
    ) -> None:
        """Record one offer lane without retaining its bytes in RAM."""
        w = float(weight)
        oid = str(env.offer_id)
        db = bytes(debt_bytes or b"")
        if db and self.cfg.debt_lane:
            self._any_debt = True
        self._store.put_bytes(
            oid,
            self.cls,
            str(getattr(lane, "fresh_cid", "") or ""),
            str(getattr(lane, "debt_cid", "") or "") if db else "",
            bytes(fresh_bytes),
            db,
        )
        self._envelopes[oid] = env
        self._weights[oid] = w
        self.n_admitted = len(self._envelopes)

    def drop_offer(self, offer_id: str) -> None:
        oid = str(offer_id)
        self._envelopes.pop(oid, None)
        self._weights.pop(oid, None)
        self.n_admitted = len(self._envelopes)

    def fold_decoded(
        self,
        env: Any,
        lane: Any,
        weight: float,
        fresh: SparseVec,
        debt: SparseVec | None,
    ) -> None:
        """Backwards-compatible entry point when caller only holds decoded SparseVec."""
        raise RuntimeError(
            "fold_decoded without raw bytes is superseded by canonical streaming fold_bytes "
            "(preserves bit-identity with base 589306942)"
        )

    def finalize(
        self,
        *,
        w_full: float,
        evidence: Mapping[str, tuple[float, float | None]] = (),
        rows: Sequence[dict] = (),
        envelopes: Sequence[Any] | None = None,
        weights: Mapping[str, float] | None = None,
        update_guards: Any = None,
        replay_clip_scales: Mapping[tuple[str, str], float] | None = None,
        replay_class_weights: Mapping[tuple[str, str], float] | None = None,
        replay_robust: Mapping[str, tuple] | None = None,
    ) -> MergeResult:
        """Run canonical ``node_id``-order streaming ``merge_class`` (bit-identical to 589306942)."""
        _ = (evidence, rows)
        envs = list(self._envelopes.values()) if envelopes is None else list(envelopes)
        wmap = self._weights if weights is None else weights
        cohort = _StreamingCohort(
            fragment_id=self.fragment_id,
            version=self.produced - 1,
            envelopes=envs,
            packets=self._store,
            weights=wmap,
        )
        if replay_clip_scales:
            cohort.clip_scales = dict(replay_clip_scales)
        if replay_class_weights:
            cohort.class_weights = dict(replay_class_weights)
        if replay_robust:
            cohort.robust = dict(replay_robust)
        _kw = {"update_guards": update_guards} if update_guards is not None else {}
        res = merge_class(
            cohort,
            self.cls,
            self.cfg,
            view=self.view,
            w_full=float(w_full),
            version=self.produced,
            **_kw,
        )
        self.n_used = dict(res.n_used)
        self.binding_error = res.binding_error
        return res

    def close(self) -> None:
        if self._owns_store:
            self._store.close()
        self._envelopes.clear()
        self._weights.clear()


class IncrementalRoundAccumulator:
    """Per-fragment open-round canonical streaming merge container (O(1) RAM in N).

    Holds ZERO packet bytes and ZERO dense accumulators while the round is open.
    At round close, ``finalize_merges`` streams packets one-by-one in canonical
    ``node_id`` order through ``merge_class`` (``float32``), guaranteeing 100%
    arrival-order independence and bit-identity with base commit 589306942.
    """

    def __init__(
        self,
        fragment_id: int,
        version: int,
        cfg: SyncerConfig,
        views: Mapping[str, FragmentClassView],
        *,
        blob_fetcher: Callable[[str], bytes] | None = None,
        max_spool_bytes: int | None = None,
    ) -> None:
        self.fragment_id = int(fragment_id)
        self.version = int(version)
        self.produced = int(version) + 1
        self.cfg = cfg
        self.views = dict(views)
        self._store = _StreamingPacketStore(blob_fetcher=blob_fetcher, max_spool_bytes=max_spool_bytes)
        self.classes: dict[str, IncrementalClassAccumulator] = {
            cls: IncrementalClassAccumulator(
                cls,
                cfg,
                view,
                fragment_id=self.fragment_id,
                produced=self.produced,
                packet_store=self._store,
            )
            for cls, view in self.views.items()
            if cls in CLASSES
        }
        self.needs_rebuild: bool = False
        self.router_sum: torch.Tensor | None = None
        self.router_count: int = 0

    def drop_offer(self, offer_id: str) -> None:
        """Remove an evicted offer without triggering any transport rebuild."""
        oid = str(offer_id)
        self._store.drop_offer(oid)
        for acc in self.classes.values():
            acc.drop_offer(oid)

    def memory_bytes(self) -> int:
        total = sum(acc.memory_bytes() for acc in self.classes.values())
        if self.router_sum is not None:
            total += int(self.router_sum.numel()) * int(self.router_sum.element_size())
        return total

    def fold_offer_bytes(
        self,
        env: Any,
        weight: float,
        lanes: Mapping[str, tuple[bytes, bytes]],
    ) -> None:
        """Record every lane of an admitted offer into the zero-RAM streaming store."""
        for lane in env.lanes:
            acc = self.classes.get(lane.cls)
            pair = lanes.get(lane.cls)
            if acc is not None and pair is not None:
                acc.fold_bytes(env, lane, weight, pair[0], pair[1])

    def fold_router_snapshot(self, value: torch.Tensor) -> None:
        if self.needs_rebuild:
            return
        flat = value.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if self.router_sum is None:
            self.router_sum = flat.clone()
        else:
            self.router_sum.add_(flat)
        self.router_count += 1

    def finalize_merges(
        self,
        envelopes: Sequence[Any],
        weights: Mapping[str, float],
        *,
        w_full: float,
        cfg: SyncerConfig | None = None,
        update_guards: Any = None,
        replay_clip_scales: Mapping[tuple[str, str], float] | None = None,
        replay_class_weights: Mapping[tuple[str, str], float] | None = None,
        replay_robust: Mapping[str, tuple] | None = None,
    ) -> dict[str, MergeResult]:
        """Finalize every class in canonical ``node_id`` order via ``merge_class``.

        ``replay_clip_scales`` / ``replay_class_weights`` ((offer_id, cls) -> value) and
        ``replay_robust`` (cls -> recorded aggregation rule) are given only by a replay of a
        recorded round that update guards clipped, re-weighted or aggregated robustly: they reach
        ``merge_class`` the way a replayed ``Cohort`` carries them."""
        eff_cfg = self.cfg if cfg is None else cfg
        sorted_envs = sorted(
            envelopes,
            key=lambda e: (int(e.node_id), int(getattr(e, "incarnation", 0)), str(getattr(e, "offer_id", ""))),
        )
        out: dict[str, MergeResult] = {}
        for cls in sorted(self.classes):
            acc = self.classes[cls]
            if any(_lane_of(e, cls) is not None and self._store.has_entry(e.offer_id, cls) for e in sorted_envs):
                acc.cfg = eff_cfg
                _kw = {"update_guards": update_guards} if update_guards is not None else {}
                if replay_clip_scales:
                    _kw["replay_clip_scales"] = replay_clip_scales
                if replay_class_weights:
                    _kw["replay_class_weights"] = replay_class_weights
                if replay_robust:
                    _kw["replay_robust"] = replay_robust
                out[cls] = acc.finalize(
                    w_full=w_full,
                    envelopes=sorted_envs,
                    weights=weights,
                    **_kw,
                )
        return out

    def close(self) -> None:
        store = getattr(self, "_store", None)
        if store is not None:
            store.close()
        for acc in getattr(self, "classes", {}).values():
            acc.close()

    def __del__(self) -> None:
        self.close()


def merge_result_summary(result: MergeResult) -> dict:
    """Record-friendly scalars (no tensors)."""
    out = {k: v for k, v in asdict(result).items() if isinstance(v, (int, float, str, bool))}
    out.update(result.stats)
    return out


__all__ = [
    "CLASSES", "CLS_AVG", "CLS_RDA", "ENCODER_TAGS", "LANE_DEBT", "LANE_FRESH", "MEMORY_CANDIDATE",
    "MEMORY_CONTROL", "MEMORY_DD_PLAIN", "MEMORY_EF_ONLY", "MEMORY_MODES", "RADIAL_AUTO", "RADIAL_RAW",
    "RADIAL_SENT", "RADIAL_TARGETS", "WIRE_LANE_OF_CLASS", "FragmentClassView", "IncrementalClassAccumulator",
    "IncrementalRoundAccumulator", "MergeResult", "PacketBinding", "PacketBindingError", "SparseVec",
    "SyncerConfig", "all_keys_of", "block_packet_to_wire", "class_views", "class_blocks", "coordinate_ranges",
    "dd_weight", "decode_class_packet", "encode_class_packets", "f64_dot", "f64_norm", "lane_semantic_hashes",
    "majority_density", "merge_class", "merge_result_summary", "nominal_full_weight", "rda_evidence",
    "sparse_vec_lane_stats", "stat_norm", "w_full_from_roster", "weighted_consensus_rda",
]
