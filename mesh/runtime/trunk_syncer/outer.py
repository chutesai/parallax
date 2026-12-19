"""Syncer outer step: coupled memory on candidate buffers (design v6/v7,
`ops/a0/SYNCER_ALGORITHM_20260904.md` sections 4.3-4.5).

SIGN CONVENTION (shared with S2's learner and the validated box path): the
packets carry the DISPLACEMENT `theta - Pub` (`_encode_fragment_lanes`), so
the merged `F`, `Dd`, `M` are displacements and the syncer publishes
`Pub' = Pub + eta * (F + Dd' + M)` -- exactly `_apply_merged_fragment`'s
`new_ref = ref + outer_lr * (fresh + momentum + debt)`. Nothing here negates.

Memory modes (`SyncerConfig.memory_mode`):

  control    the validated `coupled_memory_coefficients` pipeline unchanged:
             progress ramp over `ramp_boundaries` versions, mu_max 0.2 -> 0.7,
             alignment gate clip((cos(F, u) - floor) / (full - floor)),
             negative-alignment decay of the stored u, momentum cap
             (0.25 -> 0.75 x ||F||) on the exposed term AND the stored u,
             debt offer cap (0.25 -> 0.5 x ||F||), combined stale cap
             (0.5 -> 1.0 x ||F||), sensitive scale 0.5 on mu and every cap
             for the `avg` class; mass = 1; u = 0 gives cos = 0 -> gate 0
             (the validated first-version behaviour).
  candidate  control + (a) sent-norm radial target (merge.py), (b) mass-
             weighted intake u' = mu_eff u + mass F, (c) excess-debt damping
             xs = clip((rho - r0) / r0, 0, 1) on the momentum cap (exposed M
             and stored u); design zero branch u = 0 -> gate 1. r0 is a
             per-DENSITY-STAGE EMA of rho (`ClassController.stages`, keyed by
             the cohort's majority fresh density `merge.density`): it warms
             up over the first `r0_warmup_versions` UPDATE versions of the
             stage with xs = 0 and is then frozen for that stage (a stage
             that comes back keeps its state: a flip-flopping majority never
             restarts warm-up); an undefined rho (no g_norm > 0 row) is not
             observed. `r0_track_alpha > 0` keeps a slow EMA after warm-up.
  ef_only    control with mu_max = 0 EXACTLY (raw radial target, mass 1, the
             validated gate behaviour, no excess-debt damping): the momentum
             ablation of the validated recipe, not of candidate.
  dd_plain   fixed mu = 0.9, no gate, no caps, Dd plain (s_debt = 1).

Zero branch in EVERY mode (before the mode-specific math): ||F|| = 0 =>
M = Dd' = 0, u decayed by mu_eff (0 in the coupled arms since cos(0, u) = 0;
0.9 in dd_plain), s_debt = 0 when debt was offered (none of it was applied)
and 1 when none was (nothing to re-credit).

`s_debt` is, in EVERY mode, the final per-class coefficient actually applied
to the offered debt after every cap (offer cap x stale cap) -- the validated
`accepted_debt_scale`; the box re-credits `(1 - s_debt) * deq(debt)`.

Arm switch (review r-final #8; production matrix control <-> {control_a,
candidate, ef_only}): a switch is detected per class when the memory mode
or `cfg.config_epoch` differs from what the class controller last stepped
with. State carried across: `Pub`, `u` (subject to the new arm's regular
momentum cap on the first version, no windup), the ramp, the bounds and the
RMS window (syncer), W_full (recomputed by the syncer); a switch INTO
candidate restarts every r0 stage (xs = 0 for the warm-up). On the first
version after a switch the exposed momentum is additionally capped at the
PREVIOUS version's applied ||M|| (0 when the previous arm exposed none: then
M = 0 on that version and ramps normally afterwards), so an arm change never
produces an outsized first step.

Transaction: `outer_step` never mutates `u` or the merge result. The
controller state is a candidate buffer too: S1a passes `copy.deepcopy(st.ctl)`
(marked as a candidate copy by `ControllerState.__deepcopy__`) and that copy
IS updated in place and swapped at commit. A caller that passes a LIVE state
(never deep-copied) gets pure behaviour: the live object is untouched and the
updated copy comes back as `StepResult.ctl_next` -- a halt can never advance
hidden optimizer state (Review math r1 #4).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from mesh.runtime.coupled_sparse_rda import (
    _linear_ramp,
    coupled_memory_coefficients,
    maximum_debt_scale_for_stale_cap,
)
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    MEMORY_CANDIDATE,
    MEMORY_DD_PLAIN,
    MEMORY_EF_ONLY,
    MEMORY_MODES,
    MergeResult,
    SyncerConfig,
    f64_dot,
    f64_norm,
    stat_norm,
)

__all__ = [
    "ClassController", "ControllerState", "StageState", "StepResult", "SyncerConfig", "outer_step", "MEMORY_MODES",
    "stage_key",
]

_TINY = float(np.finfo(np.float32).tiny)


def stage_key(density: float) -> str:
    """Density-stage key of the r0 map (a canonical string so it survives
    JSON checkpoints)."""
    return f"{float(density):.6g}"


# --------------------------------------------------------------------------
# controller state (checkpointed; canonical-JSON safe)
# --------------------------------------------------------------------------

@dataclass
class StageState:
    """r0 memory of one density stage: EMA (alpha = 1/count during warm-up,
    i.e. the unbiased running mean; `track_alpha` afterwards when > 0)."""

    r0: float = 0.0
    count: int = 0
    frozen: bool = False

    def observe(self, rho: float, *, warmup: int, track_alpha: float) -> None:
        if not math.isfinite(rho):
            return
        if self.frozen:
            if track_alpha > 0.0:
                self.r0 = self.r0 + track_alpha * (float(rho) - self.r0)
            return
        self.count += 1
        self.r0 = self.r0 + (float(rho) - self.r0) / float(self.count)
        if self.count >= int(warmup):
            self.frozen = True


@dataclass
class ClassController:
    """Per-class controller memory: the per-stage r0 map plus the current
    stage mirror (`r0`, `r0_frozen`, `r0_density`) and telemetry EMAs."""

    stages: dict = field(default_factory=dict)      # stage_key -> StageState
    r0: float = 0.0
    r0_frozen: bool = False
    r0_density: float = 0.0
    versions: int = 0
    mode: str = ""                  # memory mode this class last stepped with
    config_epoch: int = 0           # cfg.config_epoch it last stepped with
    m_norm_last: float = 0.0        # applied ||M|| of the last version (the switch cap)
    switches: int = 0
    rho_ema: float = 0.0
    xs_ema: float = 0.0
    f_norm_ema: float = 0.0
    m_norm_ema: float = 0.0
    mu_eff_ema: float = 0.0

    def stage(self, density: float) -> StageState:
        key = stage_key(density)
        st = self.stages.get(key)
        if st is None:
            st = StageState()
            self.stages[key] = st
        return st

    def frozen_r0(self, density: float) -> float | None:
        st = self.stages.get(stage_key(density))
        if st is None or not st.frozen:
            return None
        return float(st.r0)

    def observe_rho(self, rho: float, *, density: float, warmup: int, track_alpha: float = 0.0) -> None:
        st = self.stage(density)
        st.observe(rho, warmup=warmup, track_alpha=track_alpha)
        self.r0_density = float(density)
        self.r0 = float(st.r0)
        self.r0_frozen = bool(st.frozen)

    @property
    def r0_count(self) -> int:
        st = self.stages.get(stage_key(self.r0_density))
        return int(st.count) if st is not None else 0

    def ema(self, name: str, value: float, alpha: float) -> None:
        if not math.isfinite(value):
            return
        cur = float(getattr(self, name))
        setattr(self, name, value if self.versions == 0 else cur + alpha * (value - cur))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stages"] = {k: asdict(v) if isinstance(v, StageState) else dict(v) for k, v in sorted(self.stages.items())}
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "ClassController":
        d = dict(d)
        stages = {str(k): StageState(**dict(v)) for k, v in dict(d.pop("stages", {}) or {}).items()}
        d.pop("r0_count", None)
        d.pop("r0_sum", None)
        d.pop("r0_stage", None)
        out = cls(**d)
        out.stages = stages
        return out


@dataclass
class ControllerState:
    """Per-fragment controller state: the version ramp base, W_full (roster
    constant, set by the syncer), per-class r0 stages / EMAs. `to_dict` /
    `from_dict` make it checkpointable through S1a's controller codec. A
    deep copy is marked as a CANDIDATE buffer (`is_candidate`); only such a
    copy is mutated in place by `outer_step`."""

    fragment_id: int = 0
    ramp_base_version: int = 0
    w_full: float = 0.0
    ema_alpha: float = 0.1
    classes: dict = field(default_factory=dict)
    is_candidate: bool = field(default=False, compare=False, repr=False)

    def __deepcopy__(self, memo):
        out = ControllerState(
            fragment_id=int(self.fragment_id), ramp_base_version=int(self.ramp_base_version),
            w_full=float(self.w_full), ema_alpha=float(self.ema_alpha),
            classes={k: copy.deepcopy(v, memo) for k, v in self.classes.items()},
        )
        out.is_candidate = True
        memo[id(self)] = out
        return out

    def candidate(self) -> "ControllerState":
        return copy.deepcopy(self)

    def commit(self) -> "ControllerState":
        """Mark a swapped-in candidate as the live state (optional; a live
        state that still carries the flag is merely re-copied by the next
        `outer_step` that receives it un-copied)."""
        self.is_candidate = False
        return self

    def cls_state(self, cls: str) -> ClassController:
        st = self.classes.get(cls)
        if st is None:
            st = ClassController()
            self.classes[cls] = st
        return st

    def to_dict(self) -> dict:
        return {
            "fragment_id": int(self.fragment_id),
            "ramp_base_version": int(self.ramp_base_version),
            "w_full": float(self.w_full),
            "ema_alpha": float(self.ema_alpha),
            "classes": {str(k): v.to_dict() for k, v in sorted(self.classes.items())},
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> "ControllerState":
        out = cls(
            fragment_id=int(d.get("fragment_id", 0)),
            ramp_base_version=int(d.get("ramp_base_version", 0)),
            w_full=float(d.get("w_full", 0.0)),
            ema_alpha=float(d.get("ema_alpha", 0.1)),
        )
        for k, v in dict(d.get("classes", {})).items():
            out.classes[str(k)] = ClassController.from_dict(v)
        return out


# --------------------------------------------------------------------------
# step
# --------------------------------------------------------------------------

@dataclass
class StepResult:
    """Candidate buffers of one class: `D = eta * (F + Dd' + M)` is the dense
    pre-encode update `publish` encodes; `D_exact = eta * (F + Dd')` and the
    unscaled exposed momentum `M` are kept for telemetry/tests; `u_new` the
    committed velocity, `s_debt` the fraction of the offered debt that
    entered the update (the box re-credits `(1 - s_debt) * deq(debt)`);
    `ctl_next` the controller state to commit (the candidate copy that was
    passed in, or a fresh copy when a live state was passed)."""

    D_exact: torch.Tensor
    M: torch.Tensor
    u_new: torch.Tensor
    s_debt: float
    stats: dict
    cls: str = ""
    merge: MergeResult | None = None
    Dd_applied: torch.Tensor | None = None
    D: torch.Tensor | None = None
    ctl_next: ControllerState | None = None


def _cosine(a: torch.Tensor, b: torch.Tensor, a_norm: float, b_norm: float) -> float:
    """`scalar_cosine` semantics: 0 when either vector is zero."""
    denom = a_norm * b_norm
    if denom <= _TINY:
        return 0.0
    return max(-1.0, min(1.0, f64_dot(a, b) / denom))


def _scale(t: torch.Tensor, s: float) -> torch.Tensor:
    return t * np.float32(s)


def stale_cap_debt_scale_fixed_order(momentum: torch.Tensor, debt: torch.Tensor, cap: float) -> float:
    """Largest s in [0, 1] with ||momentum + s * debt|| <= cap (the combined stale cap), under the sealed
    `outer_arithmetic = 1`.

    The formula and the branches of `coupled_sparse_rda.maximum_debt_scale_for_stale_cap`, with every sum
    taken by `f64_dot` (double precision, fixed order) instead of the tensor library's single precision
    `.norm()` and `torch.dot`: the result is the same bytes on every processor type, vector width and
    thread count. The cap and the result are rounded to single precision once, as there."""
    cap = max(0.0, float(np.float32(cap)))
    a, b, mm = f64_dot(debt, debt), f64_dot(momentum, debt), f64_dot(momentum, momentum)
    if math.sqrt(max(0.0, mm + 2.0 * b + a)) <= cap:
        return 1.0
    if math.sqrt(mm) > cap:
        return 0.0
    if a <= _TINY:
        return 1.0
    c = mm - cap * cap
    root = (-b + math.sqrt(max(0.0, b * b - a * c))) / a
    return float(np.float32(min(1.0, max(0.0, root))))


def outer_step(
    u: torch.Tensor, merge: MergeResult, cfg: SyncerConfig, ctl: ControllerState | None, *, version: int, cls: str,
    controls: Any = None,
) -> StepResult:
    """Section 4.5 for one class. `u` is the committed velocity (fragment-flat
    fp32; not mutated), `version` the version being PRODUCED (one-based; the
    progress ramp is keyed by `version - ctl.ramp_base_version`).

    `controls` (default None = bit-identical to the validated math) is the
    operator's `outer_momentum` DIAGNOSTIC OVERRIDE
    (`mesh/runtime/runtime_controls.py`, an object with `mu`, `floor`,
    `force_apply`, `reset`): `reset` zeroes the committed velocity before
    the step; `mu` replaces the ramped ceiling `mu_max` (every mode);
    `force_apply` sets the alignment gate to 1 and, on a cancelled round
    (||F|| = 0), exposes `M = mu_eff u` capped at the class's fresh-norm EMA
    x the momentum cap ratio (x `cap_mult`) (and, on the first version after an arm switch,
    at the previous applied ||M||) instead of exposing nothing (u itself is
    still decayed by mu_eff: to 0 in the coupled arms, by the fixed mu in
    dd_plain); `floor` raises the
    EXPOSED M to at least `floor x ||F||` after every cap (M only, never the
    stored u: no windup); `cap_mult` multiplies the coupled momentum cap
    ratio for the exposed M AND the stored u (control / candidate / ef_only;
    the debt offer and combined stale caps are not scaled; dd_plain has
    no caps except the forced cancelled-round one, which it scales too).
    It never touches a guard: non-finite values still
    reach the engine's `nonfinite` halt, the aggregate bounds still halt,
    admission fencing happens before this function, and
    `D = eta (F + Dd' + M)` / `s_debt` keep their meaning.  Stats gain
    `rc_*` keys only when a control is present."""
    cfg.validate()
    # D5 shares kappa's existing capped math for both rda and avg.
    if controls is None and getattr(cfg, "outer_momentum_rule", "gated") == "force_apply_0.9_capped":
        from mesh.runtime.runtime_controls import OuterMomentumControl
        controls = OuterMomentumControl(mu=0.9, force_apply=True, cap_mult=1.0)
    mode = cfg.memory_mode
    # sealed outer_arithmetic: 1 = every scalar below from fixed-order double precision sums
    fixed_order = int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1
    norm_of = f64_norm if fixed_order else stat_norm
    if ctl is None:
        ctl = ControllerState()
    if not ctl.is_candidate:
        ctl = copy.deepcopy(ctl)  # pure: a live state is never mutated
    cs = ctl.cls_state(cls)
    boundary = max(1, int(version) - int(ctl.ramp_base_version))
    sens = float(cfg.sensitive_momentum_scale) if cls == CLS_AVG else 1.0
    eta = float(cfg.outer_lr)

    f = merge.F.detach().float().reshape(-1)
    dd = merge.Dd.detach().float().reshape(-1)
    u0 = u.detach().float().reshape(-1)
    if u0.numel() != f.numel() or dd.numel() != f.numel():
        raise ValueError("u, F and Dd must be fragment-flat vectors of one length")
    # runtime_controls outer_momentum override (diagnostic; None = validated math)
    rc_mu = None if controls is None else getattr(controls, "mu", None)
    rc_floor = None if controls is None else getattr(controls, "floor", None)
    rc_force = bool(controls is not None and getattr(controls, "force_apply", False))
    rc_reset = bool(controls is not None and getattr(controls, "reset", False))
    rc_cap_mult = None if controls is None else getattr(controls, "cap_mult", None)
    if controls is not None:
        for name, value, hi in (("mu", rc_mu, 0.99), ("floor", rc_floor, 4.0), ("cap_mult", rc_cap_mult, 8.0)):
            if value is not None and not (isinstance(value, (int, float)) and math.isfinite(float(value))
                                          and 0.0 <= float(value) <= hi):
                raise ValueError(f"runtime_controls outer_momentum.{name} out of range: {value!r}")
        if rc_cap_mult is not None and float(rc_cap_mult) <= 0.0:
            raise ValueError(f"runtime_controls outer_momentum.cap_mult must be > 0: {rc_cap_mult!r}")
    # operator multiplier on the coupled momentum cap ratio (exposed M and stored u); debt caps untouched
    cap_mult = 1.0 if rc_cap_mult is None else float(rc_cap_mult)
    if rc_reset:
        u0 = torch.zeros_like(u0)

    # algebraic scalars: fixed-order f64 (replay-stable across thread counts)
    f_norm = float(merge.F_norm) if (getattr(merge, "F_norm", 0.0) > 0.0 and not getattr(merge, "cancelled", False)) else f64_norm(f)
    u_norm = f64_norm(u0)
    dd_norm = f64_norm(dd)
    cos = _cosine(f, u0, f_norm, u_norm)
    progress = 1.0 if cfg.ramp_boundaries <= 1 else min(1.0, (boundary - 1) / float(cfg.ramp_boundaries - 1))
    density = float(getattr(merge, "density", 0.0) or 0.0)
    if density <= 0.0:
        density = cfg.density_at_version(version)
    rho = float(getattr(merge, "rho", math.nan))
    candidate_arm = mode == MEMORY_CANDIDATE
    switched = cs.versions > 0 and (cs.mode != mode or int(cs.config_epoch) != int(cfg.config_epoch))
    if switched:
        cs.switches += 1
        if candidate_arm:
            cs.stages.clear()   # a switch INTO candidate restarts the warm-up (xs = 0 for r0_warmup_versions)
            cs.r0, cs.r0_frozen = 0.0, False
    m_prev = float(cs.m_norm_last) if switched else float("inf")
    damping = cfg.damping_enabled() and mode != MEMORY_DD_PLAIN   # (c): candidate, or the explicit switch
    r0 = cs.frozen_r0(density) if damping else None
    debt_ignored = float((getattr(merge, "stats", {}) or {}).get("debt_ignored", 0.0)) > 0.0

    xs = 0.0
    coef = None
    if mode == MEMORY_DD_PLAIN:
        gate = 1.0
        mu_max = float(cfg.dd_plain_momentum)
        mu_eff = mu_max
        u_stored = u0
    else:
        coef = coupled_memory_coefficients(
            boundary_index=boundary,
            ramp_boundaries=cfg.ramp_boundaries,
            fresh_momentum_cos=cos,
            momentum_start=cfg.momentum_start,
            momentum_end=cfg.momentum_end,
            momentum_alignment_floor=cfg.momentum_alignment_floor,
            momentum_alignment_full=cfg.momentum_alignment_full,
            momentum_cap_start=cfg.momentum_cap_start,
            momentum_cap_end=cfg.momentum_cap_end,
            debt_offer_cap_start=cfg.debt_offer_cap_start,
            debt_offer_cap_end=cfg.debt_offer_cap_end,
            combined_stale_cap_start=cfg.combined_stale_cap_start,
            combined_stale_cap_end=cfg.combined_stale_cap_end,
            rda_max_amplification_start=cfg.rda_amp_parsed()[0],
            rda_max_amplification_end=cfg.rda_amp_parsed()[1],
        )
        gate = float(coef.alignment_gate)
        if candidate_arm and u_norm == 0.0 and f_norm > 0.0:
            gate = 1.0  # design zero branch: u = 0 => gate 1 (candidate only)
        mu_max = _linear_ramp(cfg.momentum_start, cfg.momentum_end, progress)
        if mode == MEMORY_EF_ONLY:
            mu_max = 0.0
        mu_eff = mu_max * gate * sens
        # negative-alignment decay of the stored velocity (validated)
        u_stored = _scale(u0, cfg.negative_momentum_decay) if cos < 0.0 else u0

    if rc_mu is not None:
        mu_max = float(rc_mu)          # operator ceiling (every mode, ef_only included)
    if rc_force:
        gate = 1.0                     # alignment gate bypassed (the negative-alignment decay stays)
    if rc_mu is not None or rc_force:
        # dd_plain has no gate and no sensitive scale (fixed mu): the override
        # only replaces its ceiling, it never introduces the avg-class 0.5
        mu_eff = mu_max if mode == MEMORY_DD_PLAIN else mu_max * gate * sens
    mass = float(merge.mass) if candidate_arm else 1.0
    cap_mom = cap_mom_eff = cap_debt = cap_stale = float("inf")
    scale_m = s_pre = s_stale = 1.0
    rc_floor_scale = 1.0
    rc_forced_zero = False

    if f_norm == 0.0:
        # zero branch, every mode: M = Dd' = 0, u decayed by mu_eff
        u_new = _scale(u_stored, mu_eff)
        m = torch.zeros_like(f)
        dd_applied = torch.zeros_like(f)
        s_debt = 0.0 if dd_norm > 0.0 else 1.0
        if coef is not None:
            cap_mom = cap_mom_eff = cap_debt = cap_stale = 0.0
            scale_m = s_pre = 0.0 if dd_norm > 0.0 else 1.0
        if rc_force and u_norm > 0.0 and mu_eff > 0.0:
            # force_apply on a cancelled round: expose the decayed velocity
            # M = u' = mu_eff u (documented contract; NOT mu_eff u' =
            # mu_eff^2 u, which under-exposed by a factor mu_eff).
            # Everything "relative to the update" uses the class's fresh-norm
            # EMA as the reference (this round's F is zero); Dd' stays 0 and
            # s_debt keeps its meaning (nothing of the offered debt applied).
            # The stored u' stays the uncapped decayed velocity (it only
            # shrinks: no windup).
            rc_forced_zero = True
            ref = float(cs.f_norm_ema)
            m = u_new.clone()
            m_norm = f64_norm(m)
            cap_ratio = (float(coef.momentum_cap_ratio) if coef is not None else 1.0) * cap_mult
            cap_mom = cap_mom_eff = ref * cap_ratio * sens
            scale_m = min(1.0, cap_mom_eff / max(m_norm, _TINY))
            if scale_m != 1.0:
                m = _scale(m, scale_m)
                m_norm = m_norm * scale_m
            if switched and m_norm > m_prev:
                # first version after an arm switch: exposure capped at the
                # previous applied ||M|| (same rule as the F > 0 branch)
                m = _scale(m, m_prev / max(m_norm, _TINY))
                m_norm = min(m_norm, m_prev)
            if rc_floor is not None and ref > 0.0:
                target = float(rc_floor) * ref
                if 0.0 < m_norm < target:
                    rc_floor_scale = target / m_norm
                    m = _scale(m, rc_floor_scale)
    else:
        intake = _scale(f, mass) if mass != 1.0 else f
        u_new = _scale(u_stored, mu_eff)
        u_new = u_new + intake
        m = _scale(u_new, mu_eff)
        dd_applied = dd.clone()
        if mode == MEMORY_DD_PLAIN:
            s_debt = 1.0
            if switched:
                m_norm = f64_norm(m)
                if m_norm > m_prev:
                    m = _scale(m, m_prev / max(m_norm, _TINY))   # first-version exposure cap, M only
        else:
            assert coef is not None
            cap_mom = f_norm * float(coef.momentum_cap_ratio) * cap_mult * sens
            if damping and r0 is not None and r0 > 0.0 and math.isfinite(rho):
                xs = min(1.0, max(0.0, (rho - r0) / r0))
            cap_mom_eff = cap_mom * (1.0 - xs)
            m_norm = f64_norm(m)
            scale_m = min(1.0, cap_mom_eff / max(m_norm, _TINY))
            if scale_m != 1.0:
                m = _scale(m, scale_m)
                u_new = _scale(u_new, scale_m)  # no windup: the stored u is capped too
                m_norm = m_norm * scale_m
            if switched and m_norm > m_prev:
                # first version after an arm switch: exposure capped at the previous applied ||M||
                # (M only; the stored u already carries the new arm's regular cap)
                m = _scale(m, m_prev / max(m_norm, _TINY))
            cap_debt = f_norm * float(coef.debt_offer_cap_ratio) * sens
            if dd_norm > 0.0:
                s_pre = min(1.0, cap_debt / max(dd_norm, _TINY))
                if s_pre != 1.0:
                    dd_applied = _scale(dd_applied, s_pre)
                cap_stale = f_norm * float(coef.combined_stale_cap_ratio) * sens
                if fixed_order:
                    s_stale = stale_cap_debt_scale_fixed_order(m, dd_applied, cap_stale)
                else:
                    s_stale = float(
                        maximum_debt_scale_for_stale_cap(
                            m, dd_applied, stale_cap_norm=torch.tensor(cap_stale, dtype=torch.float32),
                        ).item()
                    )
                if s_stale != 1.0:
                    dd_applied = _scale(dd_applied, s_stale)
                s_debt = s_pre * s_stale  # the FINAL applied coefficient (every mode)
            else:
                s_debt = 1.0  # ||Dd|| = 0 => s_debt = 1 (nothing was rate-limited)

    if rc_floor is not None and f_norm > 0.0:
        # operator floor on the EXPOSED momentum (after every cap; M only)
        target = float(rc_floor) * f_norm
        m_now = f64_norm(m)
        if 0.0 < m_now < target:
            rc_floor_scale = target / m_now
            m = _scale(m, rc_floor_scale)
    if debt_ignored and dd_norm == 0.0:
        s_debt = 0.0   # single-lane arm: an offered debt frame was ignored -> full re-credit
    d_exact = _scale(f + dd_applied, eta)
    d = d_exact + _scale(m, eta)

    # controller update on the candidate copy (committed by the syncer)
    r0_before = float(r0) if r0 is not None else 0.0
    cs.observe_rho(rho, density=density, warmup=cfg.r0_warmup_versions, track_alpha=cfg.r0_track_alpha)
    # Stored as m_norm_last: the cap of the exposed momentum on the first version after a switch, and part
    # of the checkpointed controller state. A library reduction unless the fixed-order arithmetic is sealed.
    m_norm_out = norm_of(m)
    alpha = float(ctl.ema_alpha)
    cs.ema("rho_ema", rho, alpha)
    cs.ema("xs_ema", xs, alpha)
    cs.ema("f_norm_ema", f_norm, alpha)
    cs.ema("m_norm_ema", m_norm_out, alpha)
    cs.ema("mu_eff_ema", mu_eff, alpha)
    cs.versions += 1
    cs.mode = mode
    cs.config_epoch = int(cfg.config_epoch)
    cs.m_norm_last = m_norm_out

    stats = {
        "mode": mode, "boundary": boundary, "progress": progress, "cos_F_u": cos, "gate": gate, "mu_max": mu_max,
        "mu_eff": mu_eff, "mass": mass, "xs": xs, "r0": r0_before, "r0_frozen": 1.0 if r0 is not None else 0.0,
        "density": density, "rho": rho, "cap_mom": cap_mom, "cap_mom_eff": cap_mom_eff, "cap_debt": cap_debt,
        "cap_stale": cap_stale, "momentum_scale": scale_m, "s_pre": s_pre, "s_stale": s_stale, "s_debt": s_debt,
        "F_norm": f_norm, "Dd_offered_norm": dd_norm, "Dd_applied_norm": norm_of(dd_applied), "M_norm": m_norm_out,
        "u_norm": norm_of(u_new), "D_exact_norm": norm_of(d_exact), "D_norm": norm_of(d), "sens": sens,
        "cancelled": 1.0 if bool(getattr(merge, "cancelled", False)) else 0.0, "damping": 1.0 if damping else 0.0,
        "debt_ignored": 1.0 if debt_ignored else 0.0, "switched": 1.0 if switched else 0.0,
        "switch_cap": (m_prev if switched else float("inf")), "config_epoch": float(cfg.config_epoch),
        "r0_track_alpha": float(cfg.r0_track_alpha),
        "momentum_to_fresh": m_norm_out / f_norm if f_norm > 0.0 else 0.0,
        "momentum_debt_blocked": float(f_norm > 0.0 and mu_eff > 0.0 and xs >= 1.0),
    }
    if controls is not None:
        # present ONLY under an override: records without a control keep
        # their exact key set and bytes
        stats.update({
            "rc_active": 1.0,
            "rc_mu": -1.0 if rc_mu is None else float(rc_mu),
            "rc_floor": -1.0 if rc_floor is None else float(rc_floor),
            "rc_force": 1.0 if rc_force else 0.0,
            "rc_reset": 1.0 if rc_reset else 0.0,
            "rc_floor_scale": float(rc_floor_scale),
            "rc_forced_zero": 1.0 if rc_forced_zero else 0.0,
            "rc_cap_mult": -1.0 if rc_cap_mult is None else float(rc_cap_mult),
        })
    return StepResult(
        D_exact=d_exact, M=m, u_new=u_new, s_debt=float(s_debt), stats=stats, cls=cls, merge=merge,
        Dd_applied=dd_applied, D=d, ctl_next=ctl,
    )


def step_summary(step: StepResult) -> dict[str, Any]:
    return dict(step.stats)
