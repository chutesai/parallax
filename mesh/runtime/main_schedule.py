"""Original main LR clocks, epoch latch and scheduled-rate calculation.

Shared by the ordinary trainer and installed native backends. Callers supply
accepted inputs and own checkpoint state; no device, environment or authority
is initialized here. Numerical branches are the original trainer's branches.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

from mesh.runtime import lambda_lr
from mesh.runtime.lambda_seal import LambdaSealRefusal

@dataclass(frozen=True)
class _TokenLrSchedule:
    stepdowns: tuple[tuple[int, float], ...]  # (global_tokens, multiplier)
    anneal_start_tokens: int  # 0 = no terminal anneal
    anneal_end_tokens: int
    anneal_shape: str  # "linear" | "1-sqrt" | "cosine"
    min_ratio: float
    fallback_tokens_per_step: float
    spec: str = ""
    warmup_tokens: int = 0
    scale_floor: bool = False
    preflight_scratch: bool = False


def _floor_preserving_live_decay(
    entry: float, floor: float, decay: float, live_mult: float
) -> float:
    """One anneal interpolant with the live LR multiplier folded in so the
    FLOOR IS NEVER SCALED (NEXT.md §5, review fix 2026-09-16):

        value = floor + (max(m * entry, floor) - floor) * decay

    ``entry`` is the level the anneal starts from (the plateau: peak x
    step-downs, or an override's anchor), ``floor`` the absolute anneal
    floor (--lr-min-ratio x peak, or the override's min_ratio x peak) and
    ``m`` the product of live ``--lr-multiplier`` interventions. With m = 1
    this is byte-identical to the sealed interpolant. The multiplier
    scales H, the value the plateau actually reached, and the anneal runs
    from m*H to the SAME absolute floor -- so one x0.7 during the stable
    phase gives 1.4e-4 on the plateau, 5.51e-5 at 900B and 2e-5 at 1.0T
    for the 2e-4 / 2e-5 / 800B->1T 1-sqrt plan, instead of ending at
    1.4e-5. Capped at m*entry so a multiplier that pushes the plateau
    BELOW the floor is honoured plainly (monotone; the operator asked for
    it) rather than lifted back up to the floor."""
    scaled = float(live_mult) * float(entry)
    return min(scaled, floor + (max(scaled, floor) - floor) * decay)


def _token_schedule_decay_mult(
    schedule: _TokenLrSchedule, global_tokens: int, live_mult: float = 1.0
) -> float:
    """Pure decay multiplier for a served-token reading.

    Monotone non-increasing in tokens: the step-down product only ever
    shrinks, the anneal interpolant only ever shrinks, and their min is
    taken so a step-down landing inside the anneal window stays monotone.
    At tokens >= anneal_end the multiplier is EXACTLY min_ratio.

    ``live_mult`` (the runtime_controls ``lr`` multiplier, 1.0 = sealed)
    scales the plateau -- warm-up/stable/step-down values are exactly
    m x sealed -- and inside the anneal the interpolant runs from the
    scaled entry level to the UNSCALED floor (_floor_preserving_live_decay):
    the floor is absolute, never a live-intervention product."""
    tokens = max(0, int(global_tokens))
    if schedule.spec == lambda_lr.SPEC:
        rung = 1.0
        for threshold, value in schedule.stepdowns:
            if tokens >= threshold:
                rung = value
        return float(live_mult) * rung * min(1.0, tokens / schedule.warmup_tokens)
    if schedule.spec == "fine3_wsd_1sqrt_v1":
        if schedule.warmup_tokens and tokens < schedule.warmup_tokens:
            return float(live_mult) * (tokens / float(schedule.warmup_tokens))
        anneal_start = int(schedule.anneal_start_tokens)
        anneal_end = int(schedule.anneal_end_tokens)
        floor = float(schedule.min_ratio)
        if anneal_end <= anneal_start or tokens < anneal_start:
            rung = 1.0
            for threshold, value in schedule.stepdowns:
                if threshold <= tokens and (anneal_end <= anneal_start or threshold < anneal_start):
                    rung = value
            return float(live_mult) * rung
        if tokens >= anneal_end:
            return (
                float(live_mult) * floor
                if schedule.scale_floor
                else _floor_preserving_live_decay(floor, floor, 0.0, live_mult)
            )
        span = float(anneal_end - anneal_start)
        progress = min(1.0, max(0.0, (tokens - anneal_start) / span))
        seg_t = anneal_start
        seg_r = 1.0
        for threshold, value in schedule.stepdowns:
            if threshold <= tokens:
                seg_r = value
                if threshold >= anneal_start:
                    seg_t = threshold
        p_seg = (seg_t - anneal_start) / span
        if schedule.anneal_shape == "linear":
            rem = (1.0 - progress) / max(1e-12, 1.0 - p_seg)
        elif schedule.anneal_shape == "cosine":
            rem = (0.5 * (1.0 + math.cos(math.pi * progress))) / max(
                1e-12, 0.5 * (1.0 + math.cos(math.pi * p_seg))
            )
        else:  # "1-sqrt"
            rem = (1.0 - math.sqrt(progress)) / max(1e-12, 1.0 - math.sqrt(p_seg))
        return (
            float(live_mult) * (floor + (seg_r - floor) * rem)
            if schedule.scale_floor
            else _floor_preserving_live_decay(seg_r, floor, rem, live_mult)
        )
    mult = 1.0
    for threshold, factor in schedule.stepdowns:
        if tokens >= threshold:
            mult *= factor
    mult *= float(live_mult)
    if schedule.anneal_end_tokens > 0 and tokens >= schedule.anneal_start_tokens:
        entry_mult = 1.0  # step-down product in force when the anneal begins
        for threshold, factor in schedule.stepdowns:
            if threshold <= schedule.anneal_start_tokens:
                entry_mult *= factor
        span = float(
            schedule.anneal_end_tokens - schedule.anneal_start_tokens
        )
        progress = min(
            1.0, (tokens - schedule.anneal_start_tokens) / span
        )
        if schedule.anneal_shape == "linear":
            decay = 1.0 - progress
        elif schedule.anneal_shape == "cosine":  # half-cosine: a whole-run cosine when anneal_start = warm-up end
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:  # "1-sqrt" (the WSD terminal-anneal shape)
            decay = 1.0 - math.sqrt(progress)
        floor = schedule.min_ratio
        anneal_mult = (float(live_mult) * (floor + (entry_mult - floor) * decay)
                       if schedule.scale_floor else
                       _floor_preserving_live_decay(entry_mult, floor, decay, live_mult))
        mult = min(mult, anneal_mult)
    if schedule.warmup_tokens:
        mult *= min(1.0, tokens / schedule.warmup_tokens)
    return mult


class _GlobalTokenClock:
    """Monotonic fleet-wide served-token clock feeding the LR schedule.

    - ``bind_source`` takes DynamicShardSampler.global_served_tokens (a
      callable returning int | None).
    - Readings are clamped to max-seen: a stale/missing value can only
      HOLD the schedule, never rewind it (never raises LR back up).
    - Per-completed-step cache: every consumer computing the LR for a
      given step (main optimizer, Muon boundary rates, mirrors, replay
      lanes) sees the same reading; sized to out-span the deepest replay
      window (publish deadline ~1200 steps).
    - Never-observed clock: LOUD warning + step-derived fallback tokens
      (completed_step * fallback rate; 0 rate holds the stable phase) —
      an outage is impossible to miss and impossible to mis-schedule.
    """

    _CACHE_STEPS = 4096

    def __init__(self) -> None:
        self._source: Callable[[], int | None] | None = None
        self._max_seen: int | None = None
        self._returned_max: int = 0
        # Review final review L1: a step-derived FALLBACK value is
        # PROVISIONAL — it must never floor a later REAL observation.
        # A joiner entering at pack step S applied LR before its first
        # grant; the synthetic S*rate estimate could sit past a
        # step-down threshold and freeze the joiner's LR there forever
        # (the no-rewind clamp doing exactly its job on the wrong
        # number). The first REAL grant reading REPLACES a provisional
        # floor in either direction; the clamp engages only between
        # real observations.
        self._returned_provisional: bool = False
        self._per_step: dict[int, int] = {}
        self._available: dict[int, bool] = {}
        self._fallback_warnings = 0
        # L2: G's committed clock reader once the dyn seam is bound (reader only).
        self._committed = None

    def bind_source(self, source: Callable[[], int | None]) -> None:
        if self._committed is not None:
            raise RuntimeError(
                "single committed clock: the trainer is a reader; a legacy served-token source cannot be bound"
            )
        self._source = source

    def bind_committed(self) -> None:
        """L2 (A5-02, A5-15): the committed allocation clock is the only writer of this clock's time.

        After binding, ``observe`` (every legacy writer: grant echo, HTTP refresh, checkpoint max_seen)
        refuses, ``bind_source`` refuses, and time arrives only through ``observe_committed`` from the
        step boundary's agreed sample.
        """
        from mesh.data.clock import ClockReader

        self._committed = ClockReader(None)
        self._source = None

    def committed_bound(self) -> bool:
        return self._committed is not None

    def observe_committed(self, sample: Mapping[str, object]) -> None:
        """The step boundary's agreed sample: monotone (clock_seq, served); a fork/regression refuses."""
        if self._committed is None:
            raise RuntimeError("committed clock is not bound")
        current = self._committed.offer(dict(sample))
        self._max_seen = int(current["served"])

    def reset(self) -> None:
        self.__init__()

    def max_seen(self) -> int | None:
        """Highest REAL observation, or None if the clock never saw one.

        Checkpoint-persisted (B19): provisional step-derived fallbacks
        are deliberately excluded — persisting a synthetic floor would
        resurrect exactly the frozen-LR joiner bug the provisional path
        exists to avoid.
        """
        return self._max_seen

    def reading(self) -> dict[str, float]:
        """Observability (2026-09-09): what the schedule last keyed on.

        ``tokens`` = the last value returned to a consumer, ``provisional``
        = 1.0 while that value is the step-derived fallback (no real
        grant reading yet / outage before the first), ``observed`` = 1.0
        once any real reading exists. Logged on the rank-0 metrics row
        so a box keying LR on the fallback is visible to the watches.
        """
        return {
            "tokens": float(self._returned_max),
            "provisional": 1.0 if self._returned_provisional else 0.0,
            "observed": 1.0 if self._max_seen is not None else 0.0,
        }

    def observe(self, raw: object) -> None:
        if self._committed is not None:
            raise RuntimeError(
                "single committed clock: the trainer is a reader; legacy token-clock writer refused"
            )
        try:
            value = int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return  # malformed reading never moves LR
        if value < 0:
            return
        if self._max_seen is None or value > self._max_seen:
            self._max_seen = value

    def tokens_for_completed_step(
        self, completed_step: int, *, fallback_tokens_per_step: float = 0.0
    ) -> int:
        step = int(completed_step)
        cached = self._per_step.get(step)
        if cached is not None:
            return cached
        if self._committed is not None:
            # L2: allocation time is the committed sample the step boundary agreed on every rank.
            # No source poll, no step-derived fallback, no provisional floor: a step computed
            # before the first boundary sample is a sequencing bug and refuses.
            current = self._committed.current
            if current is None:
                raise RuntimeError(
                    "committed clock has no sample yet: the step boundary must sample before any LR "
                    "computation (prime at the sampler site)"
                )
            tokens = max(int(current["served"]), self._returned_max)
            self._returned_provisional = False
            self._returned_max = tokens
            self._available[step] = True
            self._per_step[step] = tokens
            if len(self._per_step) > self._CACHE_STEPS:
                for key in sorted(self._per_step)[: -self._CACHE_STEPS // 2]:
                    del self._per_step[key]
                    self._available.pop(key, None)
            return tokens
        available = self._max_seen is not None and self._source is None
        if self._source is not None:
            try:
                reading = self._source()
            except Exception:  # noqa: BLE001 - outage: hold max-seen
                reading = None
            if reading is not None:
                self.observe(reading)
                available = True
        if self._max_seen is not None:
            tokens = self._max_seen
        else:
            tokens = int(max(0, step) * max(0.0, fallback_tokens_per_step))
            self._fallback_warnings += 1
            if (
                self._fallback_warnings == 1
                or self._fallback_warnings % 100 == 0
            ):
                print(
                    "lr_token_clock_UNAVAILABLE step="
                    f"{step} fallback_tokens_per_step="
                    f"{fallback_tokens_per_step:g} derived_tokens={tokens} "
                    "(token-keyed LR schedule running on STEP-DERIVED "
                    "tokens: no grant reading yet -- one line at step 1 "
                    "means the clock was not primed before the first "
                    "step; repeats every 100 calls mean a shard-authority "
                    "outage; see lr_token_clock_provisional in the row)",
                    flush=True,
                )
        # Step-monotone floor between REAL observations: LR must never
        # move back toward peak on a clock transition. But a floor set
        # by a PROVISIONAL (step-derived fallback) value yields to the
        # first real observation in either direction (L1: joiners).
        if self._max_seen is not None:
            if self._returned_provisional:
                # First real reading after provisional returns: adopt
                # it outright, then clamp from here on. Invalidate the
                # provisional per-step cache entries ONCE, here — doing
                # this on every real-clock call wiped the 4096-step
                # replay cache that canonical/offload FAA replays rely
                # on (Review convergence review interference finding).
                self._returned_provisional = False
                self._returned_max = tokens
                self._per_step = {
                    k: v for k, v in self._per_step.items() if k >= step
                }
            tokens = max(tokens, self._returned_max)
            self._returned_max = tokens
        else:
            self._returned_provisional = True
            tokens = max(tokens, self._returned_max)
            self._returned_max = tokens
        self._available[step] = available
        self._per_step[step] = tokens
        if len(self._per_step) > self._CACHE_STEPS:
            for key in sorted(self._per_step)[: -self._CACHE_STEPS // 2]:
                del self._per_step[key]
                self._available.pop(key, None)
        return tokens


class _LrEpochLatch:
    """Authority-latched LR epoch transitions (Review final review B18).

    Per-box grant-derived token clocks lag the authority's global cursor
    by grant timing, so boxes crossing a x0.7 step-down on their OWN
    clocks could straddle the transition by up to a grant window each
    (~hundreds of millions of tokens across a 20-box roster). The shard
    authority therefore LATCHES each configured threshold as it crosses
    its true global cursor, minting an ``effective_step`` = (max
    completed step any box reported) + a safety horizon — and every box
    applies epoch i's multiplier starting at EXACTLY that step,
    fleet-identical by construction regardless of grant timing.

    - ``bind_source`` takes DynamicShardSampler.lr_epoch_latch (a
      callable returning ((threshold_tokens, effective_step), ...) or
      None while no authority has echoed the feature).
    - Pairs merge first-seen-wins and only ever GROW (the authority
      persists a latch before echoing it, so pairs are immutable).
    - Per-completed-step cache: every consumer computing the LR for a
      given step sees the same latch view, replay lanes included.
    - Feature-absent fallback (authority predates B18 / thresholds
      unconfigured): the schedule falls back to per-box token-threshold
      crossing with a LOUD once-per-100-steps warning naming the skew
      bound — degraded timing can never be silent.
    """

    _CACHE_STEPS = 4096

    def __init__(self) -> None:
        self._source: Callable[[], object] | None = None
        self._skew_bound_tokens = 0
        self._pairs: dict[int, int] = {}
        self._supported = False
        self._per_step: dict[int, tuple[tuple[int, int], ...] | None] = {}
        self._last_step = 0
        self._fallback_warnings = 0

    def bind_source(
        self, source: Callable[[], object], *, skew_bound_tokens: int = 0
    ) -> None:
        self._source = source
        self._skew_bound_tokens = int(skew_bound_tokens)

    def reset(self) -> None:
        self.__init__()

    def last_completed_step(self) -> int:
        """Highest completed step this box has computed an LR for.

        Echoed to the authority on every /grant so latched effective
        steps land beyond every box's present position.
        """
        return self._last_step

    def supported(self) -> bool:
        """Whether any authority (or checkpoint seed) marked the latch
        feature live. Checkpoint-persisted as a TRI-STATE with the pairs
        (Review r3 merge flip 3): unsupported (None) / supported-empty
        ([]) / pairs — a resumed box that had a live-but-uncrossed latch
        must NOT fall back to per-box token crossing."""
        return self._supported

    def observe_pairs(self, pairs: object) -> None:
        """Merge latched pairs (grant echoes or checkpoint seed).

        Any non-None value marks the feature as live — including an
        empty tuple (authority echoes thresholds, nothing crossed yet).
        """
        if pairs is None:
            return
        self._supported = True
        try:
            items = [(int(t), int(s)) for t, s in pairs]  # type: ignore[union-attr]
        except (TypeError, ValueError):
            return  # malformed echo never moves the latch
        for threshold, effective_step in items:
            if threshold <= 0 or effective_step < 0:
                continue
            self._pairs.setdefault(threshold, effective_step)

    def snapshot(self) -> list[tuple[int, int]]:
        """Checkpoint payload: the merged latched pairs (B18 + B19)."""
        return sorted(self._pairs.items())

    def epoch(self) -> int:
        """Number of latched (crossed) thresholds this box knows about."""
        return len(self._pairs)

    def latched_for_step(self, completed_step: int, *, token_marks=(), global_tokens=0, record_token_marks=True) -> dict[int, int] | None:
        """Lambda fires each mark on the first optimizer clock >= that mark.

        B18's delayed effective_step remains the legacy policy. Lambda uses
        its token boundary instead: a delayed local-step gate would violate
        pure sched(T), and boxes can be at different steps at the same T.
        Only the optimizer head armed by _runtime_lr_mark_training_step may
        record crossings; lookahead/replay consumers cannot fire a mark.
        The existing latch records the actual local crossing step and travels
        through B19/join packs. Equal T gives equal LR with no threshold
        straddle at that T; this does not synchronise stale grant clocks.
        Warmup/end are reporting epochs and never change the stepdown product.
        """
        step = int(completed_step)
        if step > self._last_step:
            self._last_step = step
        if step in self._per_step and not (token_marks and record_token_marks):
            cached = self._per_step[step]
            return dict(cached) if cached is not None else None
        if self._source is not None:
            try:
                incoming = self._source()
                if not token_marks:
                    self.observe_pairs(incoming)
            except SystemExit:
                raise  # threshold/lineage refusals must never be softened
            except Exception:  # noqa: BLE001 - outage: hold what we have
                pass
        if token_marks and record_token_marks:
            self.observe_pairs((t, step) for t in token_marks if global_tokens >= t)
        view = (
            tuple(sorted(self._pairs.items())) if self._supported else None
        )
        if view is None:
            self._fallback_warnings += 1
            if (
                self._fallback_warnings == 1
                or self._fallback_warnings % 100 == 0
            ):
                print(
                    "lr_epoch_latch_UNAVAILABLE step="
                    f"{step} skew_bound_tokens={self._skew_bound_tokens} "
                    "(no authority has echoed latched LR epochs; falling "
                    "back to PER-BOX token-threshold crossing — boxes "
                    "may straddle an LR transition by up to the named "
                    "bound; configure MESH_LR_EPOCH_THRESHOLDS on the "
                    "shard authority)",
                    flush=True,
                )
        self._per_step[step] = view
        if len(self._per_step) > self._CACHE_STEPS:
            for key in sorted(self._per_step)[: -self._CACHE_STEPS // 2]:
                del self._per_step[key]
        return dict(view) if view is not None else None


def _token_schedule_authority_thresholds(
    schedule: _TokenLrSchedule,
) -> tuple[int, ...]:
    """The threshold list the shard authority must be configured with.

    Step-down thresholds plus the anneal START (its beginning is
    epoch-latched too; the interpolation inside stays token-smooth
    because the anneal is continuous). Sorted unique — the identity the
    trainer validates against the authority's echo. Lambda reports warmup end and both rungs through B18.
    """
    if schedule.spec in (lambda_lr.SPEC, "fine3_wsd_1sqrt_v1"):
        return (schedule.warmup_tokens, *(t for t, _ in schedule.stepdowns))
    thresholds = {int(threshold) for threshold, _mult in schedule.stepdowns}
    if schedule.anneal_end_tokens > 0:
        thresholds.add(int(schedule.anneal_start_tokens))
    return tuple(sorted(thresholds))


def _token_schedule_epoch_decay_mult(
    schedule: _TokenLrSchedule,
    latched: Mapping[int, int],
    completed_step: int,
    global_tokens: int,
    live_mult: float = 1.0,
) -> float:
    """Decay multiplier under authority-latched epochs (B18).

    Each step-down applies from EXACTLY its latched effective step
    (legacy step-down policy); the anneal STARTS at its authority-issued
    token threshold, independent of local-step skew, and interpolates
    on that same fleet-token clock. A
    threshold the authority has not latched yet never applies — even if
    this box's token clock already crossed it (that per-box crossing is
    the exact skew B18 removes). ``live_mult`` folds in exactly as in
    _token_schedule_decay_mult (legacy floor never scaled). Lambda uses
    the same token multiplier directly, with explicit rung values and token
    crossings rather than B18's delayed local-step gates.
    """
    if schedule.spec in (lambda_lr.SPEC, "fine3_wsd_1sqrt_v1"):
        return _token_schedule_decay_mult(schedule, global_tokens, live_mult)
    step = int(completed_step)
    mult = 1.0
    for threshold, factor in schedule.stepdowns:
        effective_step = latched.get(int(threshold))
        if effective_step is not None and step >= effective_step:
            mult *= factor
    mult *= float(live_mult)
    if schedule.anneal_end_tokens > 0:
        # The threshold key is issued by the authority and survives its durable
        # latch/replay. A local effective step is never a cooldown boundary:
        # stragglers can be thousands of updates behind while sharing this clock.
        boundary = int(schedule.anneal_start_tokens)
        if boundary in latched and int(global_tokens) >= boundary:
            entry_mult = 1.0
            for threshold, factor in schedule.stepdowns:
                if threshold <= schedule.anneal_start_tokens:
                    entry_mult *= factor
            span = float(
                schedule.anneal_end_tokens - schedule.anneal_start_tokens
            )
            progress = min(
                1.0,
                max(
                    0.0,
                    (int(global_tokens) - schedule.anneal_start_tokens)
                    / span,
                ),
            )
            if schedule.anneal_shape == "linear":
                decay = 1.0 - progress
            elif schedule.anneal_shape == "cosine":
                decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            else:  # "1-sqrt"
                decay = 1.0 - math.sqrt(progress)
            floor = schedule.min_ratio
            anneal_mult = _floor_preserving_live_decay(entry_mult, floor, decay, live_mult)
            mult = min(mult, anneal_mult)
    return mult


def scheduled_lr_for_completed_step(
    args, completed_step: int, *, head, consume_head, schedule_for_args,
    token_clock, epoch_latch, live_multiplier, live_override,
    batch_ramp_for_args, join_ramp_steps, apply_override,
) -> float:
    warmup = max(1, int(args.warmup))
    step_f = float(max(0, int(completed_step)))
    # The live operator multiplier (runtime_controls ``lr``): folded into the
    # DECAY below so it scales the plateau and the anneal's entry level but
    # never the absolute anneal floor (NEXT.md §5; _floor_preserving_live_decay).
    live_mult = float(live_multiplier)
    # §12 stage seams (B21): --warmup-anchor-step re-anchors the STEP-
    # keyed warmup at the seam, so a stage resumed at absolute step S
    # (with moments dropped) re-runs the full fresh warmup from S exactly
    # like a step-0 launch — the campaign warmup-in-steps rule applied at
    # every stage boundary. 0 (the default) is byte-identical history.
    warmup_anchor = max(
        0, int(getattr(args, "warmup_anchor_step", 0) or 0)
    )
    warmup_step_f = float(max(0, int(completed_step) - warmup_anchor))
    warmup_mult = min(1.0, warmup_step_f / float(warmup))
    token_schedule = schedule_for_args(args)
    if token_schedule is not None:
        if token_schedule.spec:
            resolved = getattr(args, "_lambda_lr_per_step", {})
            if int(completed_step) in resolved:
                if head:
                    consume_head()
                return resolved[int(completed_step)]
            if head:
                # Consume before any replay/offload query can use the permit.
                consume_head()
        # b018 token-keyed WSD: the decay trunk follows GLOBAL SERVED
        # TOKENS (fleet-size invariant); warmup above stays in STEPS.
        tokens = token_clock.tokens_for_completed_step(
            int(completed_step),
            fallback_tokens_per_step=token_schedule.fallback_tokens_per_step,
        )
        if token_schedule.spec:
            warmup_mult = 1.0  # token warmup lives in the shared decay path
            missing_lambda_clock = not token_clock._available.get(int(completed_step), False)
        # B18: step-down/anneal-start TIMING comes from the authority's
        # latched (epoch, effective_step) pairs — fleet-identical by
        # construction. Per-box token crossing survives only as the
        # loud fallback for a pre-B18 authority.
        latched = epoch_latch.latched_for_step(
            int(completed_step),
            token_marks=_token_schedule_authority_thresholds(token_schedule) if token_schedule.spec else (),
            global_tokens=tokens,
            record_token_marks=(head and (not token_schedule.spec or not missing_lambda_clock)),
        )
        if latched is not None:
            decay_mult = _token_schedule_epoch_decay_mult(
                token_schedule, latched, int(completed_step), tokens
            )
            decay_mult_live = decay_mult if live_mult == 1.0 else _token_schedule_epoch_decay_mult(
                token_schedule, latched, int(completed_step), tokens, live_mult
            )
        else:
            decay_mult = _token_schedule_decay_mult(token_schedule, tokens)
            decay_mult_live = decay_mult if live_mult == 1.0 else _token_schedule_decay_mult(
                token_schedule, tokens, live_mult
            )
    else:
        plateau_end = int(getattr(args, "lr_plateau_steps", 0))
        decay_end = int(getattr(args, "lr_decay_steps", 0))
        min_ratio = float(getattr(args, "lr_min_ratio", 0.0))
        if (
            plateau_end > warmup
            and decay_end > plateau_end
            and step_f > float(plateau_end)
        ):
            progress = min(
                1.0, (step_f - float(plateau_end)) / float(decay_end - plateau_end)
            )
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            decay_mult = min_ratio + (1.0 - min_ratio) * cosine
            # Same floor-preserving rule as the token anneal: the live
            # multiplier scales the plateau, never --lr-min-ratio.
            decay_mult_live = decay_mult if live_mult == 1.0 else _floor_preserving_live_decay(
                1.0, min_ratio, cosine, live_mult
            )
        else:
            decay_mult = 1.0
            decay_mult_live = live_mult
    # The schedule = (peak x decay) x ramps: the live override (below) replaces
    # only the decayed BASE, so a warm-up, batch ramp or join ramp in progress
    # keeps rising on top of it (Review integrated review #4). ``base_lr_decayed``
    # is the SEALED base (multiplier-free: the override anchors on it);
    # ``base_lr_live`` carries the live multiplier floor-preservingly.
    base_lr_decayed = float(args.lr) * decay_mult
    base_lr_live = base_lr_decayed if live_mult == 1.0 else float(args.lr) * decay_mult_live
    if token_schedule is not None and token_schedule.spec and missing_lambda_clock:
        # Hold the last locally resolved BASE. A fresh joiner recomputes from
        # the restored T and m, never another box's ramp-inclusive scalar.
        base_lr_live = getattr(args, "_lambda_last_base_lr", base_lr_live)
    ramp_mult = warmup_mult
    scheduled = base_lr_live * ramp_mult  # noqa: F841 - preserve the original main calculation.
    # Batch-ramp LR coupling multiplies ON TOP of the step-based
    # warmup/plateau/cosine schedule (warmup stays STEP-indexed -- campaign
    # rule), so every consumer of the scheduled LR (main optimizer, Muon
    # per-boundary rates, surrogate mirrors, ReLoRA overrides) follows the
    # effective batch through one code path.
    batch_ramp = batch_ramp_for_args(args)
    if batch_ramp is not None:
        ramp_mult *= batch_ramp.lr_multiplier_for_completed_step(
            int(completed_step)
        )
    # JOIN LR RAMP (dynamic-join): a box entering mid-run with fresh
    # optimizer moments must not train at full schedule LR while Adam/
    # Muon calibrate (the warmup-in-steps trap, per-step moment
    # calibration). Linear 0->1 over MESH_JOIN_LR_RAMP_STEPS anchored at
    # the join step (= --start-step); multiplies on top like the batch
    # ramp so every consumer follows through this one path.
    join_ramp = int(join_ramp_steps)
    if join_ramp > 0:
        join_progress = (float(max(0, int(completed_step))) - float(
            int(args.start_step)
        )) / float(join_ramp)
        # Affine 5% -> 100% over the ramp (Review join-review #10) —
        # min(1, max(0.05, p)) would sit AT 5% for the first ~10 steps
        # and is not the intended shape.
        ramp_mult *= 0.05 + 0.95 * min(1.0, max(0.0, join_progress))
    # Live schedule override (runtime_controls ``lr`` shape/horizon): anchors
    # on the SEALED base and folds the live multiplier in floor-preservingly
    # itself (the multiplier is applied exactly once, inside the decay, on
    # every path): every consumer of the scheduled LR follows identically.
    if token_schedule is not None and token_schedule.spec and live_override is not None:
        raise LambdaSealRefusal("lambda_v2 refuses the absolute live LR floor path")
    if live_override is not None:
        base_lr_live = apply_override(
            args, int(completed_step), float(base_lr_decayed),
            token_schedule.fallback_tokens_per_step if token_schedule is not None
            else float(getattr(args, "lr_tokens_per_step", 0.0) or 0.0),
            live_mult=live_mult, live_scheduled=float(base_lr_live))
    effective_lr = base_lr_live * ramp_mult
    if (token_schedule is not None and token_schedule.spec
            and head):
        args._lambda_last_lr = effective_lr
        args._lambda_last_base_lr = base_lr_live
        resolved[int(completed_step)] = effective_lr
        if len(resolved) > token_clock._CACHE_STEPS:
            for key in sorted(resolved)[:-token_clock._CACHE_STEPS // 2]:
                del resolved[key]
        args._lambda_lr_per_step = resolved
    return effective_lr

