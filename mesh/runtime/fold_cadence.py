"""Fleet served-token windows, durable expert bookkeeping and live policy."""
from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from functools import wraps

import torch


def stage_schedule(config, accum: int, *, base_steps: int | None = None) -> dict:
    from mesh.model.federated_relora import scaled_cadence_steps

    ref = int(getattr(config, "cadence_accum_ref", 0))
    accum = int(accum) or ref
    raw = scaled_cadence_steps(int(config.fold_every if base_steps is None else base_steps), ref, accum)
    token_mode = int(getattr(config, "fold_every_tokens", 0)) > 0
    cadence = max(raw, int(getattr(config, "fold_min_steps", 0))) if token_mode else raw
    per_step = int(getattr(config, "tokens_per_step_ref", 0)) * accum // ref if ref else 0
    window = max(int(config.fold_every_tokens), int(config.fold_min_steps) * per_step) if token_mode else cadence * per_step
    restart = int(getattr(config, "restart_every_tokens", 0))
    retention = int(getattr(config, "reanchor_tokens", 0))
    versions = max(1, math.ceil(retention / window)) if retention and window else 0
    if versions > 4096:
        raise ValueError("fold cadence requires more than 4096 lineage versions")
    return dict(cadence_steps=cadence, window_tokens=window,
                fold_cadence_floor_expansion_tokens=max(0, window - int(getattr(config, "fold_every_tokens", 0))) if token_mode else 0,
                restart_every_folds=max(1, round(restart / window)) if restart and window else int(getattr(config, "restart_every_folds", 0)),
                reanchor_versions=versions)


class _CaptureMarks(dict):
    """`FleetFoldClock.captured` with mutation tracking (R37 A2).

    The token-mode due scan mirrors these marks into an int64 vector so a
    whole layer's window test is a handful of tensor ops instead of one
    Python `key_window()` per expert. Rebuilding that vector on every poll
    would put the O(E) host work straight back, so every mutation records
    the expert it touched and the scan patches only those rows. `dirty =
    None` means "unknown -- rebuild everything" (fresh object, bulk update,
    restore). Behaves exactly like the dict it replaces for every reader;
    `dict(marks)`, `state_dict()` and JSON round-trips are unaffected.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dirty = None

    def _touch(self, key) -> None:
        dirty = self.dirty
        if dirty is not None:
            dirty.add(int(key))

    def __setitem__(self, key, value) -> None:
        self._touch(key)
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        self._touch(key)
        super().__delitem__(key)

    def setdefault(self, key, default=None):
        if key not in self:
            self._touch(key)
        return super().setdefault(key, default)

    def pop(self, key, *args):
        self._touch(key)
        return super().pop(key, *args)

    def popitem(self):
        item = super().popitem()
        self._touch(item[0])
        return item

    def clear(self) -> None:
        self.dirty = None
        super().clear()

    def update(self, *args, **kwargs) -> None:
        self.dirty = None
        super().update(*args, **kwargs)

    def __ior__(self, other):
        self.dirty = None
        return super().__ior__(other)


class _DueCache:
    """Per-clock scratch for `due_experts_tokens` (R37 A2).

    `shape` is every input the window arithmetic depends on besides the
    marks themselves; a change to any of it discards the cache. `next_due`
    is the earliest fleet-token count at which ANY expert of the layer can
    become due, which makes an idle poll an O(1) comparison.
    """

    __slots__ = ("shape", "marks", "phases", "next_due")

    def __init__(self, shape) -> None:
        self.shape = shape
        self.marks = None
        self.phases = None
        self.next_due = None


def due_experts_tokens(runtime, clock, frozen_fn=None):
    """Token-mode due list for one layer, vectorised (R37 A2).

    Identical result to `[e for e in range(E) if not frozen[e] and
    clock.due(e, ...)]`, which is what it replaces: an expert is due when
    the current window's boundary is strictly beyond its capture mark, so
    with `B(e)` the smallest window boundary strictly greater than the mark
    (and not before the key's first phased boundary), `due(e) <=>
    clock.tokens >= B(e)`. `B` is a pure function of the marks and the
    window geometry, so it is cached and patched per mutated mark, and
    `min(B)` gates the whole layer: below it nothing can be due and the
    scan returns without touching a tensor -- in particular without the
    per-expert `bool(frozen_experts[e])` read, which on a CUDA box is one
    blocking device-to-host copy PER EXPERT PER POLL.
    """
    config = runtime.config
    n = int(runtime.n_experts)
    if not clock.observed or n <= 0:
        return []
    if not clock.phase_modulus:
        clock.phase_modulus = max(1, int(config.fold_every))
    modulus = int(clock.phase_modulus)
    duration = int(stage_schedule(config, runtime.cadence_accum_now)["window_tokens"])
    if duration <= 0 or modulus <= 0:
        return []
    shape = (
        duration,
        int(clock.origin),
        modulus,
        n,
        str(config.fold_phase_mode),
        int(getattr(config, "layer_phase_stride", 0) or 0),
        int(runtime.layer_ordinal),
    )
    cache = getattr(clock, "_due_cache", None)
    marks = clock.captured
    dirty = getattr(marks, "dirty", None)
    if cache is None or cache.shape != shape or cache.marks is None or cache.marks.numel() != n:
        cache = clock._due_cache = _DueCache(shape)
        cache.marks = torch.zeros(n, dtype=torch.int64)
        dirty = None
    # Take the pending mutation set BEFORE patching: anything written while
    # this scan runs lands in the fresh set and is picked up next poll,
    # never dropped on the floor.
    if isinstance(marks, _CaptureMarks):
        marks.dirty = set()
    vector = cache.marks
    if dirty is None:
        vector.zero_()
        for expert, value in marks.items():
            expert = int(expert)
            if 0 <= expert < n:
                vector[expert] = int(value)
        cache.next_due = None
    elif dirty:
        for expert in dirty:
            expert = int(expert)
            if 0 <= expert < n:
                vector[expert] = int(marks.get(expert, 0))
        cache.next_due = None
    if cache.next_due is not None and int(clock.tokens) < cache.next_due:
        return []
    phases = cache.phases
    if phases is None:
        phases = cache.phases = torch.tensor(
            [
                int(clock.phase(expert, config, layer_ordinal=runtime.layer_ordinal))
                for expert in range(n)
            ],
            dtype=torch.int64,
        )
    origins = int(clock.origin) + phases * duration // modulus
    # smallest k >= 0 with origin + k*duration > mark
    steps = torch.clamp(
        torch.div(vector - origins, duration, rounding_mode="floor") + 1, min=0
    )
    boundaries = origins + steps * duration
    cache.next_due = int(boundaries.min())
    tokens = int(clock.tokens)
    if tokens < cache.next_due:
        return []
    due = boundaries <= tokens
    if frozen_fn is not None:
        due &= ~frozen_fn()
    return torch.nonzero(due, as_tuple=False).flatten().tolist()


class FleetFoldClock:
    """Durable expert-lane clock. Missing observations HOLD, never synthesize time.

    Capture/close marks are actual token readings, so jumping over boundaries
    produces one capture and changing the fleet stage cannot replay a window.
    The trainer fences readers before updating this object.
    """
    def __init__(self, allocation_source=None):
        self.tokens = 0
        self.clock_seq = -1
        self.allocation_source = allocation_source
        self.observed = False
        self.captured = _CaptureMarks()
        self.closed = {}
        self.restarted = {}
        self.rewarm_durations = {}
        self.head_policies = {}
        self.restart_drains = {}
        self.rounds = {}
        self.round_durations = {}
        self.round_indices = {}
        self.round_policies = {}
        # Exact (policy, base, composer, sequence) terminal retirements.
        # These are not consumption ACKs: receivers keep their live heads
        # and references. Carry them on subsequent state, including repair.
        self.retired_evidence = {}
        self.retirement_pending = {}
        # Start of the first unresolved window; carrying a round must not
        # reset the hard deadline. Cleared only after a successful fold.
        self.stall_since = {}
        self.origin = 0
        self.phase_modulus = 0
        self.unavailable = 0

    def bind_allocation_clock(self, source):
        """A5-15: bind the committed clock reader (rank-0 sample or broadcast)."""
        self.allocation_source = source

    def sample(self):
        if self.allocation_source is None:
            raise ValueError('committed allocation clock source is not bound')
        self.observe(self.allocation_source())
        return dict(clock_seq=self.clock_seq, served=self.tokens)

    def observe(self, tokens):
        # A dynamic reader accepts only a sequenced committed sample. Bare
        # integers remain the static runtime's observation interface; neither
        # path increments tokens or derives them from steps/completion counts.
        if isinstance(tokens, dict):
            seq, served = tokens.get('clock_seq'), tokens.get('served')
            if type(seq) is not int or seq < 0 or type(served) is not int or served < 0:
                raise ValueError('invalid committed allocation clock sample')
            if seq < self.clock_seq:
                return
            if served < self.tokens or (seq == self.clock_seq and served != self.tokens):
                raise ValueError('committed allocation clock regressed or forked')
            self.clock_seq = seq
            tokens = served
        elif self.allocation_source is not None:
            raise ValueError('dynamic fold cadence requires a committed clock_seq')
        if tokens is None or int(tokens) < self.tokens:
            self.unavailable += 1
            if self.unavailable == 1 or self.unavailable % 100 == 0:
                print(f"fold_clock_UNAVAILABLE held_tokens={self.tokens} fallback=HOLD count={self.unavailable}", flush=True)
            return
        self.tokens = int(tokens)
        self.observed = True
        self.unavailable = 0

    def window(self, config, accum):
        """Unphased fleet window, for aggregate telemetry and policy activation."""
        duration = stage_schedule(config, accum)["window_tokens"]
        index = max(0, (self.tokens - self.origin) // duration)
        return index, self.origin + index * duration, duration

    def phase(self, expert, config, *, layer_ordinal=0):
        """Keep the sealed reference step grid density across stages/policies."""
        if not self.phase_modulus:
            self.phase_modulus = max(1, int(config.fold_every))
        modulus = self.phase_modulus
        mode = config.fold_phase_mode
        if mode == "off":
            return 0
        if mode == "hash":
            from mesh.model.federated_relora import stable_key_phase
            return stable_key_phase(layer_ordinal, expert, modulus, salt="fold")
        return (int(expert) + int(layer_ordinal) * config.layer_phase_stride) % modulus

    def key_window(self, expert, config, accum, *, layer_ordinal=0):
        """Current window after any jump; missed boundaries are not replayed."""
        duration = stage_schedule(config, accum)["window_tokens"]
        phase = self.phase(expert, config, layer_ordinal=layer_ordinal)
        origin = self.origin + phase * duration // self.phase_modulus
        # Before the first phased boundary, index -1 is not an active round.
        index = (self.tokens - origin) // duration
        return index, origin + index * duration, duration

    def due(self, expert, config, accum, *, layer_ordinal=0):
        index, boundary, _ = self.key_window(expert, config, accum, layer_ordinal=layer_ordinal)
        return self.observed and index >= 0 and boundary > self.captured.get(int(expert), 0)

    def state_dict(self):
        result = dict(tokens=self.tokens, observed=self.observed, origin=self.origin, phase_modulus=self.phase_modulus,
                    captured=dict(self.captured), closed=dict(self.closed), restarted=dict(self.restarted), rounds=dict(self.rounds),
                    round_durations=dict(self.round_durations), round_indices=dict(self.round_indices),
                    round_policies=dict(self.round_policies),
                    retired_evidence={k: list(v) for k, v in self.retired_evidence.items()},
                    retirement_pending=dict(self.retirement_pending),
                    stall_since=dict(self.stall_since),
                    rewarm_durations=dict(self.rewarm_durations))
        # Present only when something is pinned (see publication_clock).
        if self.head_policies:
            result["head_policies"] = {k: dict(v) for k, v in self.head_policies.items()}
        if self.restart_drains:
            result["restart_drains"] = {k: dict(v) for k, v in self.restart_drains.items()}
        return result

    def restore(self, value):
        self.head_policies = {int(k): dict(v) for k, v in value.get("head_policies", {}).items()}
        self.restart_drains = {int(k): dict(v) for k, v in value.get("restart_drains", {}).items()}
        # Publications/checkpoints carry fold bookkeeping, never new allocation
        # authority. A bound dynamic reader obtains time only from its source.
        if self.allocation_source is None:
            self.tokens = max(self.tokens, int(value["tokens"]))
            self.observed = bool(value["observed"])
        self.origin = int(value.get("origin", 0))
        self.phase_modulus = int(value.get("phase_modulus", self.phase_modulus))
        self.retired_evidence = {int(k): [tuple(map(int, row)) for row in rows]
                                 for k, rows in value.get("retired_evidence", {}).items()}
        for name in ("captured", "closed", "restarted", "rewarm_durations", "rounds", "round_durations", "round_indices", "round_policies", "stall_since", "retirement_pending"):
            restored = {int(k): int(v) for k, v in value.get(name, {}).items()}
            setattr(self, name, _CaptureMarks(restored) if name == "captured" else restored)
        # A bulk restore replaces every mark: the due-scan cache (marks
        # vector, gate) cannot be patched from it, so it is discarded.
        self._due_cache = None


def fleet_clock(runtime):
    clock = getattr(runtime, "fleet_fold_clock", None)
    if clock is None:
        clock = runtime.fleet_fold_clock = FleetFoldClock()
    source = getattr(runtime, 'allocation_clock_source', None)
    if source is not None and clock.allocation_source is not source:
        clock.bind_allocation_clock(source)
    if runtime.config.fold_every_tokens and not clock.phase_modulus:
        clock.phase_modulus = max(1, int(runtime.config.fold_every))
    return clock


def capture_clock_fields(runtime, expert):
    if not runtime.config.fold_every_tokens:
        return {}
    clock = fleet_clock(runtime)
    index, boundary, duration = clock.key_window(expert, runtime.config, runtime.cadence_accum_now,
                                               layer_ordinal=runtime.layer_ordinal)
    return dict(fold_window_index=index, fleet_capture_tokens=clock.tokens,
                fold_window_tokens=duration, fold_window_origin=boundary - index * duration)


def token_restart_due(runtime, expert):
    period = int(head_policy(runtime, expert)["restart_every_tokens"])
    if not period:
        return False
    clock = fleet_clock(runtime)
    phase = 0
    if runtime.config.restart_phase_spread == "hash":
        from mesh.model.federated_relora import stable_key_phase
        folds = max(1, round(period / runtime.config.fold_every_tokens))
        phase = stable_key_phase(runtime.layer_ordinal, expert, folds, salt="restart") * period // folds
    return clock.observed and (clock.tokens + phase) // period > (clock.restarted.get(int(expert), 0) + phase) // period


def default_head_policy(runtime):
    return {"policy_version": 0, "restart_every_tokens": runtime.config.restart_every_tokens,
            "rewarm_min_updates": runtime.config.rewarm_min_steps}


def head_policy(runtime, expert):
    """An existing head keeps its policy until an authoritative reseed. A
    read never pins anything: an unpinned head answers with the sealed
    config and publishes no policy entry."""
    pinned = fleet_clock(runtime).head_policies.get(int(expert))
    return dict(pinned) if pinned is not None else default_head_policy(runtime)


def next_head_policy(runtime):
    return dict(getattr(runtime, "next_head_policy", None) or default_head_policy(runtime))


def pin_head_policy(runtime, expert, policy):
    """Pin only a live (versioned) policy; the sealed default stays implicit
    so unpinned heads publish exactly what they published before."""
    policies = fleet_clock(runtime).head_policies
    if int(policy.get("policy_version", 0)) > 0:
        policies[int(expert)] = dict(policy)
    else:
        policies.pop(int(expert), None)


def publication_clock(runtime, expert, *, restart=False):
    if not runtime.config.fold_every_tokens:
        return None
    clock = fleet_clock(runtime)
    terminal = clock.restart_drains.get(expert)
    if terminal is not None and terminal["phase"] == "RESEEDED":
        # Bounded retention: the terminal record rides ONE publication after
        # its own RESEEDED write, then leaves the clock (the owner keeps a
        # compact in-memory summary for late deliveries).
        if int(terminal.get("carried", 0)) >= 1:
            clock.restart_drains.pop(expert, None)
        else:
            terminal["carried"] = int(terminal.get("carried", 0)) + 1
    result = clock.state_dict()
    if expert in clock.rounds:
        result["closed"][expert] = clock.rounds[expert]
        result["rounds"].pop(expert, None)
        result["round_policies"].pop(expert, None)
        result["stall_since"].pop(expert, None)
    if restart:
        result["restarted"][expert] = clock.tokens
        cfg = runtime.config
        result["rewarm_durations"] = dict(clock.rewarm_durations)
        result["rewarm_durations"][expert] = cfg.rewarm_tokens
        drain = clock.restart_drains.get(expert)
        policy = (dict(drain["next_policy"])
            if drain is not None and drain["phase"] in ("COLLECT", "COMMITTED") else next_head_policy(runtime))
        # A live-versioned policy rides the restart; a head that was pinned
        # publishes an explicit default so consumers unpin after `clear`.
        if int(policy.get("policy_version", 0)) > 0 or expert in clock.head_policies:
            result.setdefault("head_policies", {})[expert] = policy
    # A per-expert artifact carries only its own bookkeeping. Sending the
    # whole layer on every expert publication would make metadata quadratic.
    result.pop("retirement_pending", None)  # owner-local publication work
    for name in ("captured", "closed", "restarted", "rewarm_durations", "rounds", "round_durations", "round_indices", "round_policies", "stall_since", "retired_evidence"):
        result[name] = {expert: result[name][expert]} if expert in result[name] else {}
    # Drain records and live-pinned policies ride the artifact only when
    # the expert actually has one: an unpinned head's clock is byte-identical
    # to the sealed delta release.
    for name in ("restart_drains", "head_policies"):
        if expert in result.get(name, {}):
            result[name] = {expert: result[name][expert]}
        else:
            result.pop(name, None)
    return result


def deadline_tokens(config, accum, *, window=None):
    import os
    window = window or stage_schedule(config, accum)["window_tokens"]
    per_step = config.tokens_per_step_ref * (accum or config.cadence_accum_ref) // config.cadence_accum_ref
    result = []
    for stem, default in (("QUORUM_GRACE", 8), ("FOLD_DEADLINE_SLACK", 16)):
        prefix = "MESH_FEDERATED_RELORA_" + stem
        if os.environ.get(prefix + "_TOKENS"):
            value = int(os.environ[prefix + "_TOKENS"])
        elif os.environ.get(prefix + "_WINDOW_FRAC"):
            value = math.ceil(float(os.environ[prefix + "_WINDOW_FRAC"]) * window)
        else:
            value = int(os.environ.get(prefix + "_STEPS", default)) * per_step
        result.append(max(0, value))
    return tuple(result)


@dataclass(frozen=True)
class FoldPolicy:
    fold_every_tokens: int
    min_steps: int
    policy_version: int
    activate_at_tokens: int

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < (1 if name == "fold_every_tokens" else 0):
                raise ValueError(f"invalid fold_cadence.{name}")
        if max(self.policy_version, self.min_steps) > 1 << 40 or self.activate_at_tokens > 1 << 62:
            raise ValueError("fold_cadence version/token boundary exceeds protocol limit")


def validate_activation(policy: FoldPolicy, *, old_version: int, old_origin: int,
                        old_cadence: int, publish_tokens: int) -> None:
    if policy.policy_version <= old_version:
        raise ValueError("fold_cadence policy_version must increase")
    if policy.activate_at_tokens <= old_origin:
        raise ValueError("fold_cadence activation must follow the old origin")
    if old_cadence < 1 or publish_tokens < 0:
        raise ValueError("fold_cadence needs the old schedule and publish tokens")
    if policy.activate_at_tokens < publish_tokens + 2 * old_cadence:
        raise ValueError("fold_cadence activation must be at least two old cadences after publish_tokens")
    if (policy.activate_at_tokens - old_origin) % old_cadence:
        raise ValueError("fold_cadence activation must be a boundary of the OLD schedule")


def policy_digest(entry: dict) -> str:
    import hashlib
    import json
    names = (*FoldPolicy.__dataclass_fields__, "publish_tokens", "old_policy_version", "old_origin_tokens", "old_window_tokens")
    return hashlib.sha256(json.dumps({k: entry[k] for k in names}, sort_keys=True).encode()).hexdigest()


def _locked(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class FoldPolicyState:
    """Durable policy history; late readers select by fleet tokens, never receipt time.

    An entry includes a publish witness so push/read share the same check.
    Actual reference/stage values must match that witness at the consumer.
    Clearing is another version containing the sealed values; absence is inert.
    """
    def __init__(self, config):
        self._lock = threading.RLock()
        self.reference = {"tokens_per_step_ref": config.tokens_per_step_ref, "cadence_accum_ref": config.cadence_accum_ref,
                          "fold_phase_modulus": max(1, int(config.fold_every)),
                          "fold_phase_mode": config.fold_phase_mode, "layer_phase_stride": config.layer_phase_stride,
                          "restart_every_tokens": config.restart_every_tokens, "reanchor_tokens": config.reanchor_tokens,
                          "stage_counts": list(config.cadence_stage_counts)}
        self.sealed = FoldPolicy(int(config.fold_every_tokens), int(config.fold_min_steps), 0, 0)
        self.policies = [self.sealed]
        self.committed_version = 0
        self.mismatches = 0

    @_locked
    def at(self, tokens: int) -> FoldPolicy:
        return next((p for p in reversed(self.policies) if p.activate_at_tokens <= tokens), self.sealed)

    @_locked
    def stage(self, entry: dict, config, accum: int) -> None:
        policy = FoldPolicy(**{k: entry[k] for k in FoldPolicy.__dataclass_fields__})
        if policy in self.policies:
            if entry.get("phase", "commit") == "commit":
                self.committed_version = max(self.committed_version, policy.policy_version)
            return
        old = self.policies[-1]
        if entry["old_policy_version"] != old.policy_version:
            raise ValueError("fold_cadence old policy witness differs from installed policy")
        from dataclasses import replace
        cfg = replace(config, fold_every=max(1, round(old.fold_every_tokens / config.tokens_per_step_ref)),
                      fold_every_tokens=old.fold_every_tokens, fold_min_steps=old.min_steps)
        cadence = stage_schedule(cfg, accum)["window_tokens"]
        if cadence != entry["old_window_tokens"] or old.activate_at_tokens != entry["old_origin_tokens"]:
            raise ValueError("fold_cadence old schedule witness differs from sealed reference/stage")
        validate_activation(policy, old_version=old.policy_version, old_origin=old.activate_at_tokens,
                            old_cadence=cadence, publish_tokens=entry["publish_tokens"])
        self.policies.append(policy)
        if entry.get("phase", "commit") == "commit":
            self.committed_version = policy.policy_version

    @_locked
    def state_dict(self) -> dict:
        return {"reference": self.reference, "sealed": asdict(self.sealed), "policies": [asdict(p) for p in self.policies],
                "committed_version": self.committed_version}

    @_locked
    def restore(self, value: dict) -> None:
        if "activate_at_step" in value.get("sealed", {}):
            raise ValueError("legacy step-keyed fold policy cannot resume as a fleet clock; see FOLD_WINDOW_FLEET_CLOCK.md migration")
        if value["sealed"] != asdict(self.sealed) or value.get("reference") != self.reference:
            raise ValueError("fold policy sealed reference differs on resume/join")
        policies = [FoldPolicy(**p) for p in value["policies"]]
        if not policies or policies[0] != self.sealed:
            raise ValueError("fold policy history lacks sealed policy")
        if any(b.policy_version <= a.policy_version or b.activate_at_tokens <= a.activate_at_tokens
               for a, b in zip(policies, policies[1:])):
            raise ValueError("fold policy history is not monotonic")
        committed = value.get("committed_version", policies[-1].policy_version)
        if committed not in {p.policy_version for p in policies}:
            raise ValueError("fold policy commit does not name a staged policy")
        self.policies = policies
        self.committed_version = committed

    @_locked
    def ready(self, tokens: int) -> bool:
        return self.at(tokens).policy_version <= self.committed_version

    @_locked
    def accepts_capture(self, version: int, tokens: int) -> bool:
        """An in-flight capture keeps the committed policy valid at capture time.

        Superseding a policy does not invalidate its unfinished work. A late
        reader capturing under that policy *after* activation is still refused.
        """
        policy = self.at(tokens)
        return version == policy.policy_version and version <= self.committed_version

    @_locked
    def owner_response(self, captured_version: int, tokens: int, *, capture_tokens: int | None = None) -> dict:
        policy = self.at(tokens)
        accepted = self.ready(tokens) and (
            captured_version == policy.policy_version if capture_tokens is None else
            captured_version <= policy.policy_version and self.accepts_capture(captured_version, capture_tokens)
        )
        self.mismatches += int(not accepted)
        return {"status": "accepted" if accepted else ("fold_policy_pending" if not self.ready(tokens) else "fold_policy_mismatch"),
                "fold_policy_version": policy.policy_version, "fold_cadence": self.state_dict()}

    @_locked
    def adopt_owner(self, response: dict) -> None:
        value = response.get("fold_cadence")
        if value:
            current = self.state_dict()
            incoming = value["policies"]
            shared = min(len(incoming), len(current["policies"]))
            if (any(value.get(k) != current[k] for k in ("reference", "sealed"))
                    or incoming[:shared] != current["policies"][:shared]):
                raise ValueError("fold policy version conflict in owner response")
            if not incoming:
                raise ValueError("fold policy history lacks sealed policy")
            committed = value.get("committed_version", incoming[-1]["policy_version"])
            if committed not in {p["policy_version"] for p in incoming}:
                raise ValueError("fold policy commit does not name a staged policy")
            # Compatible histories are prefixes. A shorter history may carry
            # a newer commit; a longer one must never roll our commit back.
            merged = value if len(incoming) > len(current["policies"]) else current
            self.restore({**merged, "committed_version": max(self.committed_version, committed)})


def policy_state(coordinator):
    factory = getattr(coordinator, "fold_policy_state", None)
    return factory() if factory is not None else None


def policy_version(coordinator) -> int:
    state = policy_state(coordinator)
    return state.at(coordinator.fold_clock_tokens()).policy_version if state else 0


def clock_metrics(config, accum: int, measured_tokens: float | None) -> dict:
    schedule = stage_schedule(config, accum)
    result = {"fold_cadence_floor_expansion_tokens": float(schedule["fold_cadence_floor_expansion_tokens"]),
              "fold_cadence_reference_window_tokens": float(schedule["window_tokens"])}
    if measured_tokens is not None and schedule["window_tokens"]:
        result["fold_cadence_fleet_ratio"] = measured_tokens / schedule["window_tokens"]
    return result


def retention_bound(config) -> int:
    """Sender GC must not use a newly shortened steady-stage version limit."""
    return max(stage_schedule(config, count)["reanchor_versions"]
               for count in (getattr(config, "cadence_stage_counts", ()) or (config.cadence_accum_ref,)))


def write_runtime_state(path, payload: dict) -> None:
    """Atomic, monotonic shared-box persistence even when ranks heal at different times."""
    import fcntl
    import json
    import os
    from pathlib import Path
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            held = json.loads(path.read_text())
            if held["run_id"] == payload["run_id"]:
                old = held["fold_cadence"]["policies"][-1]["policy_version"]
                new = payload["fold_cadence"]["policies"][-1]["policy_version"]
                if old > new:
                    return
                if old == new:
                    old_state, new_state = held["fold_cadence"], payload["fold_cadence"]
                    if any(old_state[k] != new_state[k] for k in ("reference", "sealed", "policies")):
                        raise ValueError("fold policy version has conflicting durable values")
                    if old_state.get("committed_version", old) > new_state.get("committed_version", new):
                        return
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
