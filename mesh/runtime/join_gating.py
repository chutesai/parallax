"""Join gating: verified installed-state coverage, quarantine, admission.

Review finding R4 (docs/ops/POST_START012_IMPLEMENTATION_REVIEW_20260907.md):
``run_join_hydration`` may return with the trunk installed while expert
payloads still stream, genesis rows standing in for unhydrated experts and
off-trunk families at genesis. Trunk gradients computed through stale or
genesis experts are wrong-base work; a contribution ramp does not close
that. This module makes USEFUL training conditional on VERIFIED coverage
and keeps everything learned before that inside the box.

Admission state machine (``JoinAdmissionState``; the presence heartbeat
carries it as ``admission``):

    hydrating   the trunk lane has not finished (run_join_hydration running)
    quarantine  trunk installed; compile / prepare / the two counted warmup
                steps / training steps may run, but NOTHING leaves the box:
                no trunk envelopes (TrunkLearner offer hold + fold drop), no
                expert evidence (controller capture hold), no scalar-plane
                mass (tree planes as re-anchoring observers), no indexer
                evidence (trainer hook ``contribute=False``). The relay-side
                syncer therefore never rosters the node (auto-learner
                admission happens on envelope intake only), so a quarantined
                joiner counts for no deadline and no mass.
    admitted    every lane's coverage passed; quarantine-time progress was
                DISCARDED first (trunk re-hydrated to the current committed
                publication: EF := 0, optimizer slices reset, re-warm;
                tree-plane parameters reset to their fleet references;
                controller key state reset with a restart watermark; the
                outward ramp re-anchored at the admission step). Nothing
                learned in quarantine is ever re-credited.
    refused     positive integrity evidence (an installed publication
                overwritten by a later writer, a fragment whose home has
                published while the box still holds genesis, the quarantine
                bound exceeded): JoinHydrationError, the trainer exits.

Coverage per lane (``evaluate_coverage``; every lane must pass):

    trunk     every fragment hydrated (INSTALL_HYDRATE) at the version its
              home listed, or genuinely at genesis because the home has
              published nothing; installed version within
              MESH_JOIN_TRUNK_MAX_LAG_VERSIONS of the home's CURRENT head;
              live tensors verified through the install-survival gate
              (``InstallSurvivalGate.verify_window``: displacement of every
              key of every alias against the MEASURED applied-update budget
              since the install; any alias other than the live parameter
              exact) -- the P1 machinery, run every evaluation instead of
              only at the next install. A failed verification is REFUSAL.
    experts   every routed wire key is INSTALLED (receiver active version
              and checksum equal the relay head) or PROVEN never published:
              absent from a listing of a LIVE head store (at least one
              frame for this run) -- distinct from ``tail_only`` (the chain
              moved, no keyframe yet), ``stale`` (head behind the tail),
              ``fetch_failed`` / ``deadline`` (transient) and ``refused``
              (the receiver declined), none of which count as coverage.
              An EMPTY store proves nothing (a reset relay looks the same
              as an early generation) and fails closed unless the fleet
              step is within MESH_JOIN_EXPERT_GENESIS_GRACE_STEPS. The
              newest STAMPED head (source_step > 0; owner keyframes carry 0
              = no stamp, the hydration listing's rule) must be within
              MESH_JOIN_EXPERT_MAX_LAG_STEPS of the fleet step (positive
              evidence only: an all-unstamped store has no frontier; the
              per-key version/checksum match is the judgement).
    planes    every tree plane (families outside the trunk lane) applied
              at least MESH_JOIN_PLANE_MIN_APPLIES fleet rounds since
              quarantine began (it re-anchored to the fleet mean).
    indexer   an authority bundle is installed and its age is within
              MESH_JOIN_INDEXER_MAX_AGE_STEPS.

Delayed heads: while quarantined the gate re-lists ONLY the missing keys
every MESH_JOIN_COVERAGE_EVERY steps and streams newly available heads
through the same verified path (``ExpertHydration``), so coverage passes
once the owners publish. The quarantine is bounded by PROGRESS (D5): it is
refused only when the total missing coverage has not decreased over
MESH_JOIN_QUARANTINE_STALL_EVALS consecutive evaluations (64);
MESH_JOIN_QUARANTINE_MAX_STEPS is an optional absolute ceiling (0 = off).

Exit re-hydrate (D5): the discard is still a full INSTALL_HYDRATE of every
fragment (EF := 0, optimizer reset, theta := Pub), but each absolute is served
from the box's own installed publication and only the committed records since
then cross the wire (join_hydration.LocalBaseTransport) -- the trunk is never
paid twice.

Every rank of a box runs ``JoinGate.on_step``; the leader evaluates and the
verdict is broadcast (one int) so the holds flip in lockstep. All of this
is inert unless the trainer is a MESH_JOIN_ANY_STEP=1 joiner.

Env (all read here):
  MESH_JOIN_TRUNK_MAX_LAG_VERSIONS       installed vs home head (2)
  MESH_JOIN_EXPERT_MAX_LAG_STEPS         fleet step vs newest head source_step (512)
  MESH_JOIN_EXPERT_GENESIS_GRACE_STEPS   fleet step at or below which an EMPTY head
                                         store counts as genesis (0 = never)
  MESH_JOIN_INDEXER_MAX_AGE_STEPS        bundle age bound (128)
  MESH_JOIN_PLANE_MIN_APPLIES            tree-plane rounds required (1)
  MESH_JOIN_TRUNK_LIVE_VERIFY            1 = the install-survival gate is REQUIRED
                                         for trunk coverage (default 1; 0 = harness only)
  MESH_JOIN_COVERAGE_EVERY               re-evaluation cadence in steps (8)
  MESH_JOIN_QUARANTINE_STALL_EVALS       evaluations without coverage progress before refusal (64)
  MESH_JOIN_QUARANTINE_MAX_STEPS         optional absolute quarantine ceiling in steps (0 = off)
"""
from __future__ import annotations

from mesh.runtime.join_control_gating import ControlJoinGate  # noqa: F401

from dataclasses import dataclass, field
import json
import os
import threading
import time
from typing import Callable, Mapping, Sequence

from mesh.runtime.join_hydration import (
    ExpertHydration,
    ExpertHydrationReport,
    HeadItem,
    JoinHydrationConfig,
    JoinHydrationError,
    TrunkHydrationReport,
    hydrate_trunk,
)

PHASE_HYDRATING = "hydrating"
PHASE_QUARANTINE = "quarantine"
PHASE_ADMITTED = "admitted"
PHASE_REFUSED = "refused"
PHASES = (PHASE_HYDRATING, PHASE_QUARANTINE, PHASE_ADMITTED, PHASE_REFUSED)

LANE_TRUNK = "trunk"
LANE_EXPERTS = "experts"
LANE_PLANES = "planes"
LANE_INDEXER = "indexer"
LANES = (LANE_TRUNK, LANE_EXPERTS, LANE_PLANES, LANE_INDEXER)

VERDICT_HOLD = 0
VERDICT_ADMIT = 1
VERDICT_REFUSE = 2

_MISSING_CAP = 32


def _env_int(env, name, default):
    raw = str(env.get(name, "") or "").strip()
    return int(raw) if raw else int(default)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class CoverageConfig:
    trunk_max_lag_versions: int = 2
    expert_max_lag_steps: int = 512
    genesis_grace_steps: int = 0
    indexer_max_age_steps: int = 128
    plane_min_applies: int = 1
    require_live_verify: bool = True
    reeval_every: int = 8
    quarantine_max_steps: int = 0
    quarantine_stall_evals: int = 64

    def __post_init__(self) -> None:
        if self.trunk_max_lag_versions < 0 or self.expert_max_lag_steps < 0 or self.genesis_grace_steps < 0:
            raise ValueError("lag bounds must be >= 0")
        if self.indexer_max_age_steps < 0 or self.plane_min_applies < 0:
            raise ValueError("indexer age / plane applies must be >= 0")
        if self.reeval_every < 1 or self.quarantine_max_steps < 0 or self.quarantine_stall_evals < 1:
            raise ValueError("reeval_every >= 1, quarantine_max_steps >= 0 and quarantine_stall_evals >= 1 required")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "CoverageConfig":
        env = os.environ if env is None else env
        return cls(
            trunk_max_lag_versions=_env_int(env, "MESH_JOIN_TRUNK_MAX_LAG_VERSIONS", 2),
            expert_max_lag_steps=_env_int(env, "MESH_JOIN_EXPERT_MAX_LAG_STEPS", 512),
            genesis_grace_steps=_env_int(env, "MESH_JOIN_EXPERT_GENESIS_GRACE_STEPS", 0),
            indexer_max_age_steps=_env_int(env, "MESH_JOIN_INDEXER_MAX_AGE_STEPS", 128),
            plane_min_applies=_env_int(env, "MESH_JOIN_PLANE_MIN_APPLIES", 1),
            require_live_verify=str(env.get("MESH_JOIN_TRUNK_LIVE_VERIFY", "1")).strip() != "0",
            reeval_every=_env_int(env, "MESH_JOIN_COVERAGE_EVERY", 8),
            quarantine_max_steps=_env_int(env, "MESH_JOIN_QUARANTINE_MAX_STEPS", 0),
            quarantine_stall_evals=_env_int(env, "MESH_JOIN_QUARANTINE_STALL_EVALS", 64),
        )


# --------------------------------------------------------------------------- state machine


class JoinAdmissionState:
    """Thread-safe phase holder. Transitions are monotone:
    hydrating -> quarantine -> admitted; any phase -> refused."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self.phase = PHASE_HYDRATING
        self.reason = ""
        self.since_step: int | None = None
        self.entered_at = clock()
        self.history: list[tuple[str, int | None, str]] = [(PHASE_HYDRATING, None, "")]

    def _move(self, phase: str, step: int | None, reason: str) -> None:
        with self._lock:
            successor = {PHASE_HYDRATING: PHASE_QUARANTINE, PHASE_QUARANTINE: PHASE_ADMITTED}
            if self.phase == PHASE_REFUSED:
                raise JoinHydrationError(f"join admission already refused: {self.reason}")
            if phase != PHASE_REFUSED and successor.get(self.phase) != phase:
                raise JoinHydrationError(f"join admission cannot move {self.phase} -> {phase}")
            self.phase = phase
            self.reason = str(reason)
            self.since_step = None if step is None else int(step)
            self.entered_at = self._clock()
            self.history.append((phase, self.since_step, self.reason))

    def hydrated(self, step: int) -> None:
        self._move(PHASE_QUARANTINE, step, "trunk installed; coverage pending")

    def admit(self, step: int, reason: str = "coverage verified") -> None:
        self._move(PHASE_ADMITTED, step, reason)

    def refuse(self, reason: str) -> None:
        self._move(PHASE_REFUSED, self.since_step, reason)

    def contributions_allowed(self) -> bool:
        return self.phase == PHASE_ADMITTED

    def snapshot(self) -> dict:
        with self._lock:
            return {"admission": self.phase, "admission_reason": self.reason, "admission_since_step": self.since_step}


# --------------------------------------------------------------------------- coverage reports


@dataclass
class LaneCoverage:
    lane: str
    ok: bool
    reason: str = ""
    expected: int = 0
    covered: int = 0
    missing: list[str] = field(default_factory=list)      # capped, with the class in the name
    never_published: int = 0
    lag: int | None = None
    max_lag: int | None = None
    details: dict = field(default_factory=dict)

    def summary(self) -> dict:
        out = {"lane": self.lane, "ok": bool(self.ok), "expected": self.expected, "covered": self.covered,
               "missing": len(self.missing), "never_published": self.never_published}
        if self.reason:
            out["reason"] = self.reason
        if self.lag is not None:
            out["lag"] = self.lag
        if self.max_lag is not None:
            out["max_lag"] = self.max_lag
        if self.missing:
            out["missing_sample"] = self.missing[:8]
        out.update(self.details)
        return out


@dataclass
class CoverageReport:
    step: int
    lanes: dict[str, LaneCoverage]
    refusal: str = ""          # positive integrity evidence: never wait, refuse

    @property
    def ok(self) -> bool:
        return not self.refusal and all(lane.ok for lane in self.lanes.values())

    @property
    def reasons(self) -> list[str]:
        out = [f"{name}:{lane.reason}" for name, lane in self.lanes.items() if not lane.ok]
        if self.refusal:
            out.insert(0, "refusal:" + self.refusal)
        return out

    def summary(self) -> dict:
        return {"step": int(self.step), "ok": self.ok, "reasons": self.reasons,
                "lanes": {name: lane.summary() for name, lane in self.lanes.items()}}


def _cap(items: Sequence[str]) -> list[str]:
    items = list(items)
    return items[:_MISSING_CAP] + ([f"...+{len(items) - _MISSING_CAP}"] if len(items) > _MISSING_CAP else [])


# --------------------------------------------------------------------------- trunk lane


def trunk_coverage(learner, report: TrunkHydrationReport, *, step: int, cfg: CoverageConfig,
                   frontier: Callable[[int], tuple[int, str]] | None = None, survival_gate=None) -> LaneCoverage:
    """Every fragment hydrated (or truly at genesis), within the lag bound of
    its home's current head, and the LIVE tensors verified after all hooks
    (``survival_gate.verify_window``). ``frontier(p)`` = the home's current
    ``(version, digest)`` (the learner's transport head); None = the report's
    versions stand as the frontier."""
    ids = [int(p) for p in learner.fragment_ids]
    missing: list[str] = []
    refusal = ""
    lag_max = 0
    hydrated = set(int(p) for p in report.hydrated)
    genesis = set(int(p) for p in report.genesis)
    for p in ids:
        installed = int(learner.version(p))
        head_version, head_digest = (int(report.versions.get(p, installed)), "") if frontier is None else frontier(p)
        head_version = int(head_version)
        if p in genesis:
            if head_version > 0:
                # The home has published; a genesis Pub is a wrong base, not
                # a lag. Positive evidence: refuse rather than wait.
                refusal = refusal or f"fragment {p} at genesis while its home serves version {head_version}"
            if installed > 0:
                hydrated.add(p)
            elif refusal == "":
                continue
        if p not in hydrated and p not in genesis:
            missing.append(f"f{p}:not_hydrated")
            continue
        lag = max(0, head_version - installed)
        lag_max = max(lag_max, lag)
        if lag > cfg.trunk_max_lag_versions:
            missing.append(f"f{p}:lag={lag}")
    verified = 0
    if survival_gate is None:
        if cfg.require_live_verify:
            missing.append("live_tensors:unverified (install-survival gate off; MESH_JOIN_TRUNK_LIVE_VERIFY=0 waives)")
    else:
        checks = survival_gate.verify_window(int(step), ids, point="JOIN")
        failed = [c for c in checks if not c.ok]
        verified = sum(1 for c in checks if c.alias == 0)
        if failed:
            first = failed[0]
            refusal = refusal or (f"live tensor verification failed for {len(failed)} key(s) "
                                  f"(first {first.key} alias={first.alias} rel={first.rel:.3g}: {first.reason})")
    lane = LaneCoverage(
        lane=LANE_TRUNK, ok=not missing and not refusal, expected=len(ids), covered=len(ids) - len(missing),
        missing=_cap(missing), lag=lag_max, max_lag=cfg.trunk_max_lag_versions,
        details={"hydrated": len(hydrated & set(ids)), "genesis": len(genesis & set(ids)), "live_verified_keys": verified},
    )
    lane.reason = refusal or ("; ".join(lane.missing[:3]) if missing else "")
    if refusal:
        lane.details["refusal"] = refusal
    return lane


# --------------------------------------------------------------------------- expert lane


@dataclass
class ExpertInventory:
    """Classification of every routed key from a head listing plus the
    receiver's installed (version, checksum)."""

    installed: list[str] = field(default_factory=list)
    never_published: list[str] = field(default_factory=list)   # PROVEN: absent from a live listing
    unproven: list[str] = field(default_factory=list)          # absent, but the store proves nothing
    tail_only: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    behind: list[str] = field(default_factory=list)            # head exists, box holds an older/other version
    in_flight: list[str] = field(default_factory=list)         # head exists, a frame is staged / preparing
    store_live: bool = False
    frontier_step: int = -1
    listing_error: str = ""

    @property
    def missing(self) -> list[str]:
        return ([f"{k}:unproven" for k in self.unproven] + [f"{k}:tail_only" for k in self.tail_only]
                + [f"{k}:stale" for k in self.stale] + [f"{k}:behind" for k in self.behind]
                + [f"{k}:in_flight" for k in self.in_flight])

    @property
    def fetchable(self) -> list[str]:
        """Keys whose head exists and is not installed: the re-list/fetch set."""
        return list(self.behind)


def classify_experts(heads: Mapping[str, HeadItem], wire_keys: Sequence[str],
                     installed_of: Callable[[str], tuple[int, str] | None],
                     pending_of: Callable[[str], bool] | None = None) -> ExpertInventory:
    """``pending_of(key)``: a frame is staged / preparing in the receiver
    (activated at the next model-safe boundary): such a key is ``in_flight``
    -- neither covered nor refetched."""
    inv = ExpertInventory()
    inv.store_live = any(h.has_frame for h in heads.values())
    # RC6 (b129): step evidence comes from STAMPED heads only -- the hydration
    # listing's rule (join_hydration.ExpertHydration.run). Owner-minted keyframes
    # carry source_step 0 = "no stamp"; counting them made every all-unstamped
    # store look ``fleet_step`` steps behind, so past step 512 no joiner could
    # leave quarantine. -1 = no step evidence (judged per key by version/checksum).
    steps = [int(h.source_step) for h in heads.values() if h.has_frame and int(h.source_step) > 0]
    inv.frontier_step = max(steps) if steps else -1
    for key in wire_keys:
        head = heads.get(key)
        if head is None:
            (inv.never_published if inv.store_live else inv.unproven).append(key)
            continue
        if not head.has_frame:
            inv.tail_only.append(key)
            continue
        if head.stale:
            inv.stale.append(key)
            continue
        have = installed_of(key)
        if have is not None and int(have[0]) == int(head.base_version) and str(have[1]) == str(head.state_checksum):
            inv.installed.append(key)
        elif pending_of is not None and pending_of(key):
            inv.in_flight.append(key)
        else:
            inv.behind.append(key)
    return inv


def expert_coverage(inv: ExpertInventory, *, fleet_step: int, cfg: CoverageConfig,
                    hydration_report: ExpertHydrationReport | None = None) -> LaneCoverage:
    expected = (len(inv.installed) + len(inv.never_published) + len(inv.unproven) + len(inv.tail_only)
                + len(inv.stale) + len(inv.behind) + len(inv.in_flight))
    missing = list(inv.missing)
    never = len(inv.never_published)
    reason = ""
    if inv.listing_error:
        reason = "listing_error:" + inv.listing_error
    if inv.unproven:
        if int(fleet_step) <= cfg.genesis_grace_steps and not inv.store_live:
            # Early generation, explicitly allowed: genesis rows by grace.
            never += len(inv.unproven)
            missing = [m for m in missing if not m.endswith(":unproven")]
            grace_reason = f"empty head store within genesis grace ({fleet_step} <= {cfg.genesis_grace_steps})"
        else:
            grace_reason = ""
            reason = reason or ("head store proves nothing for %d key(s): no frame for this run "
                                "(reset relay or early generation; MESH_JOIN_EXPERT_GENESIS_GRACE_STEPS)" % len(inv.unproven))
    else:
        grace_reason = ""
    lag = None
    if inv.frontier_step >= 0:
        lag = max(0, int(fleet_step) - int(inv.frontier_step))
        if lag > cfg.expert_max_lag_steps:
            missing.append(f"frontier:lag={lag}")
            reason = reason or f"newest head is {lag} steps behind the fleet step (bound {cfg.expert_max_lag_steps})"
    if hydration_report is not None and hydration_report.failed:
        # A failure is only current while the key is still missing: a key installed or
        # staged by a later refetch is covered, whatever an earlier attempt recorded.
        superseded = set(inv.installed) | set(inv.in_flight)
        for key, why in list(hydration_report.failed.items())[:_MISSING_CAP]:
            if key in superseded:
                continue
            missing.append(f"{key}:fetch_failed:{why[:40]}")
    lane = LaneCoverage(
        lane=LANE_EXPERTS, ok=not missing and not reason, expected=expected,
        covered=len(inv.installed) + never, missing=_cap(missing), never_published=never,
        lag=lag, max_lag=cfg.expert_max_lag_steps,
        details={"installed": len(inv.installed), "tail_only": len(inv.tail_only), "stale": len(inv.stale),
                 "behind": len(inv.behind), "in_flight": len(inv.in_flight), "unproven": len(inv.unproven),
                 "store_live": inv.store_live,
                 "frontier_step": inv.frontier_step,
                 **({"never_published_reason": grace_reason or "absent from a live head-store listing"} if never else {})},
    )
    lane.reason = reason or ("; ".join(lane.missing[:3]) if missing else "")
    return lane


# --------------------------------------------------------------------------- planes / indexer


def _plane_applies(plane) -> float:
    metrics = getattr(plane, "metrics", {}) or {}
    name = getattr(plane, "name", "plane")
    return float(sum(float(metrics.get(f"{name}_{mode}_applies", 0.0) or 0.0)
                     for mode in ("observer", "included", "excluded")))


def plane_coverage(planes: Sequence, applies_at_start: Mapping[str, float], *, cfg: CoverageConfig) -> LaneCoverage:
    missing = []
    for plane in planes:
        name = str(getattr(plane, "name", "plane"))
        applied = _plane_applies(plane) - float(applies_at_start.get(name, 0.0))
        if applied < cfg.plane_min_applies:
            missing.append(f"{name}:applies={int(applied)}")
    lane = LaneCoverage(lane=LANE_PLANES, ok=not missing, expected=len(planes), covered=len(planes) - len(missing),
                        missing=_cap(missing), max_lag=cfg.plane_min_applies)
    lane.reason = "; ".join(lane.missing[:3])
    return lane


def indexer_coverage(collector, *, step: int, cfg: CoverageConfig) -> LaneCoverage:
    if collector is None:
        return LaneCoverage(lane=LANE_INDEXER, ok=True, expected=0, covered=0, details={"present": False})
    version = int(getattr(collector, "base_version", -1))
    last = int(getattr(collector, "last_install_step", 0) or 0)
    age = int(step) - last
    missing = []
    if version < 0:
        missing.append("bundle:not_installed")
    elif age > cfg.indexer_max_age_steps:
        missing.append(f"bundle:age={age}")
    lane = LaneCoverage(lane=LANE_INDEXER, ok=not missing, expected=1, covered=int(not missing), missing=missing,
                        lag=age if version >= 0 else None, max_lag=cfg.indexer_max_age_steps,
                        details={"present": True, "version": version})
    lane.reason = "; ".join(missing)
    return lane


# --------------------------------------------------------------------------- holds


class TreePlaneHold:
    """Quarantine a tree plane: weight 0 (its delta never enters the fleet
    mean) with ``observer_reanchor`` (each applied round REPLACES its local
    delta by the fleet mean). ``exit(discard=True)`` additionally copies the
    fleet references back into the parameters (the local delta since the
    last apply is dropped, never shipped) and restores the plane's weight."""

    def __init__(self, planes: Sequence) -> None:
        self.planes = list(planes)
        self._saved: dict[int, tuple[float, bool]] = {}
        self.applies_at_start: dict[str, float] = {}
        self.entered = False

    def enter(self) -> None:
        for plane in self.planes:
            self._saved[id(plane)] = (float(plane.weight), bool(plane.observer_reanchor))
            plane.weight = 0.0
            plane.observer_reanchor = True
            self.applies_at_start[str(getattr(plane, "name", "plane"))] = _plane_applies(plane)
        self.entered = True

    def exit(self, *, discard: bool = True) -> int:
        reset = 0
        for plane in self.planes:
            if discard:
                params = getattr(plane, "params", {}) or {}
                references = getattr(plane, "references", {}) or {}
                import torch

                with torch.no_grad():
                    for name, param in params.items():
                        ref = references.get(name)
                        if ref is None:
                            continue
                        param.copy_(ref.to(device=param.device, dtype=param.dtype))
                        reset += 1
            weight, reanchor = self._saved.get(id(plane), (plane.weight, plane.observer_reanchor))
            plane.weight = weight
            plane.observer_reanchor = reanchor
        self.entered = False
        return reset


class RampAnchor:
    """Mutable holder for the outward contribution ramp so the gate can
    re-anchor it at the ADMISSION step (a long quarantine must not spend
    the ramp). ``scale`` is what TrunkLearner(contribution_scale=) takes."""

    def __init__(self, ramp) -> None:
        self.ramp = ramp

    @classmethod
    def from_env(cls, start_step: int, env: Mapping[str, str] | None = None) -> "RampAnchor":
        from mesh.runtime.join_hydration import ContributionRamp

        return cls(ContributionRamp.from_env(int(start_step), env))

    def scale(self, step: int) -> float:
        return float(self.ramp.scale(int(step)))

    def rebase(self, step: int) -> None:
        from dataclasses import replace

        self.ramp = replace(self.ramp, start_step=int(step))


def _emit(log, payload: Mapping) -> None:
    try:
        log("join_gating=" + json.dumps(dict(payload), sort_keys=True), flush=True)
    except TypeError:
        log("join_gating=" + json.dumps(dict(payload), sort_keys=True))
    except OSError:
        pass


# --------------------------------------------------------------------------- the gate


class JoinGate:
    """Per-process quarantine + coverage orchestrator (module docstring).

    Leader rank (holds the learner): evaluates coverage, re-lists / fetches
    delayed heads, drives the exit re-hydrate. Every rank: applies the
    broadcast verdict, flips its holds (controller evidence hold, tree
    planes, indexer) and joins the exit collective (``model_safe_boundary``).

    ``broadcast`` (rank 0 verdict -> every rank; default identity) and the
    probes are injectable so the whole protocol is unit-tested on CPU.
    """

    def __init__(
        self, *, state: JoinAdmissionState, cfg: CoverageConfig, hydration_cfg: JoinHydrationConfig,
        fleet_step: int, learner=None, wiring=None, trunk_report: TrunkHydrationReport | None = None,
        expert_hydration: ExpertHydration | None = None, head_source=None, wire_keys: Sequence[str] = (),
        installed_of: Callable[[str], tuple[int, str] | None] | None = None, stage=None,
        pending_of: Callable[[str], bool] | None = None,
        controller=None, planes: Sequence = (), indexer_collector=None, survival_gate=None,
        frontier: Callable[[int], tuple[int, str]] | None = None, ramp: RampAnchor | None = None,
        broadcast: Callable[[int], int] | None = None, is_leader: bool = True, log=print,
        clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.state = state
        self.cfg = cfg
        self.hydration_cfg = hydration_cfg
        self.fleet_step = int(fleet_step)
        self.learner = learner
        self.wiring = wiring
        self.trunk_report = trunk_report
        self.expert_hydration = expert_hydration
        self.head_source = head_source
        self.wire_keys = [str(k) for k in wire_keys]
        self.installed_of = installed_of or (lambda key: None)
        self.pending_of = pending_of
        self.stage = stage
        self.controller = controller
        self.planes = TreePlaneHold(planes)
        self.indexer_collector = indexer_collector
        self.survival_gate = survival_gate
        self.frontier = frontier
        self.ramp = ramp
        self.broadcast = broadcast or (lambda verdict: verdict)
        # multi-rank box: the quarantine-exit re-hydrate runs behind the same file barrier as the
        # initial pull (followers never wait inside an NCCL collective while the leader downloads)
        self.multi_rank = broadcast is not None
        self.barrier_env: Mapping[str, str] | None = None
        self.is_leader = bool(is_leader)
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.last_report: CoverageReport | None = None
        self.evaluations = 0
        self.refetches = 0
        self._last_reasons: list[str] | None = None
        self._pending_hydrations: list[ExpertHydration] = []
        self.metrics: dict[str, float] = {}
        self._best_deficit: int | None = None
        self._best_signature: float | None = None
        self._evals_without_progress = 0

    # -- holds ----------------------------------------------------------
    def contributions_allowed(self) -> bool:
        return self.state.contributions_allowed()

    def phase(self) -> str:
        return self.state.phase

    def install_holds(self) -> None:
        """Before hydration: every outward lane consults the state."""
        held = lambda: not self.state.contributions_allowed()  # noqa: E731
        if self.learner is not None and hasattr(self.learner, "set_offer_hold"):
            self.learner.set_offer_hold(held)
        if self.controller is not None and hasattr(self.controller, "set_evidence_hold"):
            self.controller.set_evidence_hold(held)
        self.planes.enter()

    def enter_quarantine(self, step: int) -> None:
        self.state.hydrated(step)
        self.planes.applies_at_start = {str(getattr(p, "name", "plane")): _plane_applies(p) for p in self.planes.planes}
        _emit(self.log, {"phase": PHASE_QUARANTINE, "step": int(step), "fleet_step": self.fleet_step})

    # -- coverage -------------------------------------------------------
    def _installed_of(self, key: str):
        return self.installed_of(key)

    def _list_heads(self, keys: Sequence[str]) -> tuple[dict[str, HeadItem], str]:
        if self.head_source is None:
            return {}, "no head source"
        try:
            return {h.wire_key: h for h in self.head_source.list_heads(list(keys))}, ""
        except Exception as exc:  # noqa: BLE001 - reported as a lane failure
            return {}, f"{type(exc).__name__}: {exc}"

    def _expert_inventory(self) -> ExpertInventory:
        if not self.wire_keys:
            return ExpertInventory(store_live=True)
        heads, error = self._list_heads(self.wire_keys)
        if error:
            inv = ExpertInventory(listing_error=error)
            inv.unproven = list(self.wire_keys)
            return inv
        return classify_experts(heads, self.wire_keys, self._installed_of, self.pending_of)

    def _progress_signature(self) -> float:
        """Monotone measure of durable join state (the quarantine stall metric's second leg)."""
        total = 0.0
        for key in self.wire_keys:
            try:
                have = self._installed_of(key)
            except Exception:  # noqa: BLE001 - a probe failure is no progress
                have = None
            if have is not None:
                total += float(int(have[0]) + 1)
        if self.learner is not None:
            try:
                total += float(sum(int(self.learner.version(int(p))) for p in self.learner.fragment_ids))
            except Exception:  # noqa: BLE001
                pass
        total += float(sum(_plane_applies(p) for p in self.planes.planes))
        if self.indexer_collector is not None:
            total += float(max(-1, int(getattr(self.indexer_collector, "base_version", -1))) + 1)
        return total

    def _latest_expert_hydration_report(self):
        """The freshest completed expert hydration (a refetch supersedes the
        join-time hydration): its ``failed`` map is what the coverage lane
        reports. A refetch still streaming keeps the previous report."""
        latest = self.expert_hydration.report if self.expert_hydration is not None else None
        for hydration in self._pending_hydrations:
            if hydration.done.is_set():
                latest = hydration.report
        return latest

    def _refetch(self, inv: ExpertInventory, step: int) -> None:
        """Delayed heads: stream the heads that exist and are not installed
        through the verified path (bounded by the hydration config)."""
        keys = inv.fetchable
        if not keys or self.head_source is None or self.stage is None:
            return
        live = [h for h in self._pending_hydrations if not h.done.is_set()]
        if live:
            return
        self._pending_hydrations = [ExpertHydration(self.head_source, keys, stage=self.stage, cfg=self.hydration_cfg,
                                                    clock=self.clock, log=self.log).start()]
        self.refetches += 1
        _emit(self.log, {"phase": PHASE_QUARANTINE, "step": int(step), "refetch": len(keys), "refetches": self.refetches})

    def evaluate(self, step: int) -> CoverageReport:
        step = int(step)
        self.evaluations += 1
        lanes: dict[str, LaneCoverage] = {}
        refusal = ""
        if self.learner is not None and self.trunk_report is not None:
            lane = trunk_coverage(self.learner, self.trunk_report, step=step, cfg=self.cfg, frontier=self.frontier,
                                  survival_gate=self.survival_gate)
            lanes[LANE_TRUNK] = lane
            refusal = refusal or str(lane.details.get("refusal", ""))
        elif self.learner is None and self.trunk_report is None:
            lanes[LANE_TRUNK] = LaneCoverage(lane=LANE_TRUNK, ok=True, details={"present": False})
        inv = self._expert_inventory()
        report = self._latest_expert_hydration_report()
        lanes[LANE_EXPERTS] = expert_coverage(inv, fleet_step=step, cfg=self.cfg, hydration_report=report)
        if not lanes[LANE_EXPERTS].ok and inv.fetchable:
            self._refetch(inv, step)
        lanes[LANE_PLANES] = plane_coverage(self.planes.planes, self.planes.applies_at_start, cfg=self.cfg)
        lanes[LANE_INDEXER] = indexer_coverage(self.indexer_collector, step=step, cfg=self.cfg)
        since = self.state.since_step
        # D5' (review round 1): progress = missing coverage decreased OR durable state advanced
        # (installed expert versions, installed trunk versions, plane applies, indexer bundle):
        # a joiner chasing a MOVING frontier keeps installing while its missing count stays flat.
        deficit = coverage_deficit(lanes)
        signature = self._progress_signature()
        advanced = self._best_signature is None or signature > self._best_signature
        if advanced:
            self._best_signature = signature
        if self._best_deficit is None or deficit < self._best_deficit or advanced:
            self._best_deficit = deficit if self._best_deficit is None else min(deficit, self._best_deficit)
            self._evals_without_progress = 0
        elif deficit > 0:
            self._evals_without_progress += 1
        if deficit > 0 and self._evals_without_progress >= self.cfg.quarantine_stall_evals:
            refusal = refusal or (f"quarantine coverage made no progress over {self._evals_without_progress} evaluations "
                                  f"(missing {deficit}, best {self._best_deficit}; "
                                  f"MESH_JOIN_QUARANTINE_STALL_EVALS={self.cfg.quarantine_stall_evals})")
        if (self.cfg.quarantine_max_steps > 0 and since is not None
                and step - int(since) > self.cfg.quarantine_max_steps):
            refusal = refusal or f"quarantine exceeded {self.cfg.quarantine_max_steps} steps (since {since})"
        self.metrics["join/coverage_deficit"] = float(deficit)
        self.metrics["join/coverage_evals_without_progress"] = float(self._evals_without_progress)
        out = CoverageReport(step=step, lanes=lanes, refusal=refusal)
        self.last_report = out
        for name, lane in lanes.items():
            self.metrics[f"join/coverage_{name}_ok"] = 1.0 if lane.ok else 0.0
            self.metrics[f"join/coverage_{name}_missing"] = float(len(lane.missing))
        self.metrics["join/coverage_ok"] = 1.0 if out.ok else 0.0
        self.metrics["join/never_published"] = float(lanes[LANE_EXPERTS].never_published)
        reasons = out.reasons
        if reasons != self._last_reasons or out.ok:
            _emit(self.log, {"phase": self.state.phase, **out.summary()})
            self._last_reasons = reasons
        return out

    # -- per step ---------------------------------------------------------
    def on_step(self, step: int) -> str:
        """Every rank, at the model-safe boundary. Returns the phase."""
        step = int(step)
        if self.state.phase in (PHASE_ADMITTED, PHASE_REFUSED):
            return self.state.phase
        if self.state.phase == PHASE_HYDRATING:
            raise JoinHydrationError("join gate stepped before the trunk lane finished")
        since = int(self.state.since_step or step)
        due = (step - since) % self.cfg.reeval_every == 0
        verdict = VERDICT_HOLD
        reason = ""
        if self.is_leader and due:
            report = self.evaluate(step)
            if report.refusal:
                verdict, reason = VERDICT_REFUSE, report.refusal
            elif report.ok:
                verdict = VERDICT_ADMIT
        verdict = int(self.broadcast(verdict))
        if verdict == VERDICT_REFUSE:
            self.state.refuse(reason or "coverage refusal (leader)")
            _emit(self.log, {"phase": PHASE_REFUSED, "step": step, "reason": self.state.reason})
            raise JoinHydrationError("join refused: " + self.state.reason)
        if verdict == VERDICT_ADMIT:
            self._exit_quarantine(step)
        return self.state.phase

    def _exit_quarantine(self, step: int) -> None:
        """Discard everything learned in quarantine, then admit."""
        discarded: dict = {}
        nonce = None
        if self.multi_rank and self.wiring is not None:
            import secrets as _secrets
            nonce = int(self.broadcast(_secrets.randbits(62) if self.is_leader else 0))   # every rank is here: immediate
        env = self.barrier_env if self.barrier_env is not None else os.environ
        if nonce is not None and self.learner is None:
            from mesh.runtime.join_boot import wait_barrier
            wait_barrier(env, nonce, log=self.log)
        try:
            self._exit_rehydrate(discarded)
        except BaseException as exc:
            if nonce is not None and self.learner is not None:
                from mesh.runtime.join_boot import write_barrier
                write_barrier(env, nonce, "failed", error=f"{type(exc).__name__}: {exc}")
            raise
        if nonce is not None and self.learner is not None:
            from mesh.runtime.join_boot import write_barrier
            write_barrier(env, nonce, "done")
        self._exit_finish(step, discarded)

    def _exit_rehydrate(self, discarded: dict) -> None:
        if self.learner is not None:
            # Trunk: re-hydrate to the CURRENT committed publication (EF 0,
            # optimizer slices reset, re-warm) -- the same path the join
            # used; installs staged for the collective below.
            # Delta: absolutes served from the installed publications, only the moved records
            # downloaded (join_hydration.LocalBaseTransport); paced like any training box.
            report = hydrate_trunk(self.learner, cfg=self.hydration_cfg, clock=self.clock, sleep=self.sleep,
                                   log=self.log, swap=self.wiring is None, unpaced=False, local_base=True)
            discarded["trunk_rehydrated"] = len(report.hydrated)
            discarded["trunk_rehydrate_bytes"] = int(report.bytes_received)
            self.trunk_report = report

    def _exit_finish(self, step: int, discarded: dict) -> None:
        if self.wiring is not None:
            # Collective: the leader swaps + fans out, followers receive.
            self.wiring.model_safe_boundary(step)
        discarded["plane_params_reset"] = self.planes.exit(discard=True)
        if self.controller is not None and hasattr(self.controller, "reset_promotion_key_state") and self.wire_keys:
            keys = _expert_keys(self.wire_keys)
            if keys:
                try:
                    self.controller.reset_promotion_key_state(keys, watermark=step)
                    discarded["controller_keys_reset"] = len(keys)
                except Exception as exc:  # noqa: BLE001 - a failed reset is a refusal, never a silent re-credit
                    self.state.refuse(f"controller key-state reset failed: {exc}")
                    raise JoinHydrationError(self.state.reason) from exc
        if self.ramp is not None:
            self.ramp.rebase(step)
            discarded["ramp_rebased_to"] = step
        self.state.admit(step)
        self.metrics["join/admitted_step"] = float(step)
        _emit(self.log, {"phase": PHASE_ADMITTED, "step": step, "quarantine_steps": step - int(self.state.history[-2][1] or step),
                         "discarded": discarded, "evaluations": self.evaluations, "refetches": self.refetches})


def _missing_count(items: Sequence[str]) -> int:
    """Uncapped count of a capped missing list (``_cap`` appends ``...+N``)."""
    count = 0
    for item in items:
        text = str(item)
        if text.startswith("...+") and text[4:].isdigit():
            count += int(text[4:])
        else:
            count += 1
    return count


def coverage_deficit(lanes: Mapping[str, LaneCoverage]) -> int:
    """Total missing coverage over the lanes that fail (the quarantine stall
    metric): a failing lane counts at least 1 (a reason without a list)."""
    return sum(max(1, _missing_count(lane.missing)) for lane in lanes.values() if not lane.ok)


def _expert_keys(wire_keys: Sequence[str]) -> list:
    import re

    try:
        from mesh.runtime.async_expert_state import ExpertStateKey
    except Exception:  # noqa: BLE001 - harness without the codec
        return []
    out = []
    for key in wire_keys:
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(key))
        if match:
            out.append(ExpertStateKey(layer_index=int(match.group(1)), expert_id=int(match.group(2))))
    return out


def installed_probe(receiver) -> Callable[[str], tuple[int, str] | None]:
    """``installed_of`` over an AsyncExpertStateReceiver (active version +
    checksum per key)."""
    import re

    from mesh.runtime.async_expert_state import ExpertStateKey

    def probe(wire_key: str):
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if not match:
            return None
        key = ExpertStateKey(layer_index=int(match.group(1)), expert_id=int(match.group(2)))
        versions = getattr(receiver, "active_versions", {})
        if key not in versions:
            return None
        return int(versions[key]), str(getattr(receiver, "active_checksums", {}).get(key, ""))

    return probe


def pending_probe(receiver) -> Callable[[str], bool]:
    """``pending_of`` over an AsyncExpertStateReceiver (``has_pending_state``)."""
    import re

    from mesh.runtime.async_expert_state import ExpertStateKey

    def probe(wire_key: str) -> bool:
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if not match:
            return False
        key = ExpertStateKey(layer_index=int(match.group(1)), expert_id=int(match.group(2)))
        has = getattr(receiver, "has_pending_state", None)
        return bool(has(key)) if callable(has) else False

    return probe


def distributed_broadcast(group, device, rank: int, world_size: int) -> Callable[[int], int]:
    """Rank-0 verdict to every rank of the box (one int64), the same shape
    as the runtime-controls hold broadcast."""
    if int(world_size) <= 1:
        return lambda verdict: int(verdict)
    import torch
    import torch.distributed as dist

    buffer = torch.zeros(1, dtype=torch.int64, device=device)

    def broadcast(verdict: int) -> int:
        if int(rank) == 0:
            buffer[0] = int(verdict)
        dist.broadcast(buffer, src=0, group=group)
        return int(buffer.item())

    return broadcast
