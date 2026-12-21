"""TrunkSyncer: the per-home-fragment loop (track S1a; design of record
`ops/a0/SYNCER_ALGORITHM_20260904.md` v6 sections 2, 4.3, 4.6, 5, 7, 12).

One syncer process owns a set of HOME fragments. For each it holds the
master `Pub_p` (bf16, == the published state), its version and digest, the
per-class velocities `u_p` (fp32) and the controller state (the momentum-
lane residual is gone since review round 3: the outer update is published
as ONE dense hq4 blob); it pulls envelopes from the relay through a
`SyncerTransport`, admits them (section 5), drives the round clock, and at
close runs S1b's `merge_class` / `outer_step` / `publish`, validates the
candidate against the offline `Bounds`, builds the `VersionRecord` and
commits in section 4.3's order:

  (1) packets + blob durable under their CIDs and verified
  (2) record fsync, uncommitted
  (3) under the fragment lock: swap Pub / u / r / controller state, mark the
      record committed, expose the head.

NOOP (quorum | cohort | halt | final) leaves every piece of state untouched
and rejects every contributor (full re-credit on the boxes); it still
consumes the version. Three consecutive halts on a fragment trip the
circuit breaker: the syncer stops publishing that fragment and alarms.
Every A versions (A = MESH_TRUNK_ABSOLUTE_EVERY, counted from version 0)
the fragment is checkpointed through the transport (payloads keyed by NAME:
"pub" = raw bf16 bytes of the flat Pub, the learner-absolute format; "u" =
state blob; "controller" = codec bytes) and `replay(checkpoint, payloads,
records, packets)` rebuilds the identical state by re-running the same
calls in the same canonical order.

Commit is idempotent and reconciled: the exact record is kept in flight
until the transport's durable outcome for (fragment, version) is known;
a lost acknowledgement is resolved through `version_state` (the same
record hash => committed, ours), a different hash stops the fragment
(`commit_conflict`), anything else retries the identical record next tick.
Every put_record / commit_record / publish presents the lease credentials
(holder, term, token); the lease is renewed at half its TTL; an expired or
refused lease stops admission and publication (`lease_lost`) until a new
term is acquired. `finalize()` publishes each fragment's FINAL record
(NOOP, reason final, final=True) and seals it.

S1b's functions are resolved lazily (parallel build): inject them through
the constructor, or monkeypatch the module names `merge_class`,
`outer_step`, `publish` in tests.

GDN2 ownership migration fence (mesh/runtime/gdn2_migration.py): a migrated
fragment carries `meta['migration_epoch']` (a lane-epoch floor) and
`meta['gdn2_migration']` (the stamp); `intake` refuses envelopes whose
`fragment_generation` is below the floor as `stale_generation` (an explicit
rejected row), and `_checkpoint_meta` persists both keys. Absent keys (every
never-migrated fragment) leave the behavior unchanged.
"""
from __future__ import annotations

from mesh.runtime.trunk_syncer.density import DensityControl, DensityPolicy
from mesh.runtime.trunk_syncer import halt_resume as _halt_resume
from mesh.runtime.trunk_syncer import operator_pause as _operator_pause
from mesh.runtime.trunk_syncer import persistence as _persistence

import copy
import importlib
import logging
import math
import os
import json
import socket
import statistics
import threading
import time
from collections import deque
from dataclasses import InitVar, dataclass, field, fields, is_dataclass, replace as dc_replace
from typing import Any, Callable, ClassVar, Iterable, Mapping, Protocol, Sequence

import torch

from mesh.runtime.canonical_root import Bounds, Member, blake, canonical_json
from mesh.runtime.trunk_client import decode_state_blob, encode_state_blob, fragment_digest_of, tensor_bytes
from mesh.runtime.trunk_syncer.admission import (
    CLOSE_EARLY,
    IDENTITY_REASONS,
    REASON_IDENTITY_MISMATCH,
    REASON_LEASE_LOST,
    REASON_MALFORMED,
    REASON_NOT_HOME,
    REASON_PAYLOAD_MISMATCH,
    REASON_SEALED,
    REASON_STALE_VERSION,
    REASON_STOPPED,
    REASON_UNKNOWN_VERSION,
    CloseDecision,
    Cohort,
    RoundClock,
    SeenLedger,
    ThroughputClass,
    admit,
    contributor_weight,
    lane_is_nonzero,
    sorted_envelopes,
)
from mesh.runtime.trunk_syncer.wire import (
    ACCEPTED,
    CLASSES,
    CLS_AVG,
    CLS_RDA,
    KIND_NOOP,
    KIND_UPDATE,
    LANE_DEBT,
    LANE_FRESH,
    REASON_COHORT,
    REASON_FINAL,
    REASON_HALT,
    REASON_NONE,
    REASON_QUORUM,
    REDUCTION,
    Checkpoint,
    Contributor,
    Envelope,
    LanePacket,
    VersionRecord,
    cid_of,
    rejected,
    sort_contributors,
)

try:  # S1b's knob dataclass (outer.py); absent while the tracks build in parallel
    from mesh.runtime.trunk_syncer.outer import SyncerConfig  # type: ignore
except Exception:  # pragma: no cover - import-time optionality
    SyncerConfig = None  # type: ignore[assignment]

from mesh.runtime import said_hooks as _said_hooks
logger = logging.getLogger(__name__)

# S1b entry points. None until first use; tests monkeypatch these names.
merge_class: Callable | None = None
outer_step: Callable | None = None
publish: Callable | None = None

# Engine verdict for a candidate whose realized displacement is exactly zero
# (exact cancellation, or hq4/bf16 rounding the whole update away): recorded
# as NOOP reason cohort with every disposition rejected -- never an UPDATE
# (the box would otherwise debit its fresh packet against no installed
# change), and never a halt (nothing violated a bound).
ZERO_UPDATE = "zero_update"

_S1B = {
    "merge_class": ("mesh.runtime.trunk_syncer.merge", "merge_class"),
    "outer_step": ("mesh.runtime.trunk_syncer.outer", "outer_step"),
    "publish": ("mesh.runtime.trunk_syncer.publish", "publish"),
}


def _resolve(name: str) -> Callable:
    fn = globals().get(name)
    if fn is not None:
        return fn
    module, attr = _S1B[name]
    return getattr(importlib.import_module(module), attr)


class NotLeader(RuntimeError):
    """The relay authority refused the term lease for these fragments."""


class SyncerError(RuntimeError):
    pass


class ReplayError(SyncerError):
    """Replay did not reproduce the recorded transition."""


# --------------------------------------------------------------------------
# lease (review finding 7; cross-track contract with S3)
# --------------------------------------------------------------------------

LEASE_RENEW_FRACTION = 0.5


@dataclass(frozen=True)
class Lease:
    """A term lease from the relay authority. (holder, term, token) is
    presented on every put_record / commit_record / publish; the relay's
    commit CAS requires the exact triple AND an unexpired lease in the same
    durable transaction as the head swap. `ttl_s` 0 = a legacy term-only
    grant without expiry."""
    holder: str
    term: int
    token: str = ""
    ttl_s: float = 0.0
    acquired_at: float = 0.0

    @property
    def expires_at(self) -> float:
        return self.acquired_at + self.ttl_s if self.ttl_s > 0.0 else math.inf

    def expired(self, now: float) -> bool:
        return self.ttl_s > 0.0 and float(now) >= self.expires_at

    def renew_due(self, now: float) -> bool:
        return self.ttl_s > 0.0 and float(now) >= self.acquired_at + LEASE_RENEW_FRACTION * self.ttl_s

    def credentials(self) -> dict:
        return {"holder": self.holder, "term": int(self.term), "token": self.token}


LEASE_FILE = "lease.json"
POINTER_FILE = "checkpoint_pointer.json"
CONFIG_FILE = "config.json"

# Runtime-reconfigurable knobs (operator arm flip between versions) and the
# knobs that change the fragment layout / codec / schedule: those are
# run-epoch changes and are refused here.
RECONFIGURABLE = ("memory_mode", "radial_target", "rda_cap_ref", "learner_weight", "quorum_owners", "min_cohort", "bounds")
# Production arm transitions (user decision): from control to one of the
# canary arms and back to control; never dd_plain, never arm-to-arm.
ALLOWED_ARM_TRANSITIONS = {
    "control": ("control_a", "candidate", "ef_only"),
    "control_a": ("control",),
    "candidate": ("control",),
    "ef_only": ("control",),
}
RUN_EPOCH_KEYS = (
    "density_schedule", "debt_density_ratio", "sensitive_density", "block_size", "value_bits", "H", "tau",
    "fragments", "slack_steps", "keep_blobs", "absolute_every",
)
_RADIAL_TARGETS = ("raw", "sent")
_CAP_REFS = ("qbar", "cons")


def _bounds_from_dict(d: Mapping) -> Bounds:
    kw = {}
    for k, v in dict(d).items():
        if v == "inf":
            v = float("inf")
        elif v == "-inf":
            v = float("-inf")
        kw[str(k)] = v
    return Bounds(**kw)


def _plain_changes(changes: Mapping[str, Any]) -> dict:
    """JSON form of a change set (Bounds as its dict)."""
    return {k: (v.to_dict() if isinstance(v, Bounds) else v) for k, v in changes.items()}


def _accumulated_changes(history: Sequence[Mapping], upto_epoch: int | None = None) -> dict:
    """The change set in force at `upto_epoch` (every epoch when None):
    later epochs override earlier keys."""
    out: dict = {}
    for entry in sorted(history, key=lambda h: int(h["epoch"])):
        if upto_epoch is not None and int(entry["epoch"]) > int(upto_epoch):
            break
        out.update(dict(entry.get("changes", {})))
    return out


def config_at_epoch(base_cfg: Any, base_bounds: Bounds, history: Sequence[Mapping], epoch: int) -> tuple[Any, Bounds]:
    """(cfg, bounds) in force at config epoch `epoch` given the base config
    and the epoch history (review finding 7: replay selects per record)."""
    changes = _accumulated_changes(history, epoch)
    bounds = base_bounds
    if "bounds" in changes:
        b = changes["bounds"]
        bounds = b if isinstance(b, Bounds) else _bounds_from_dict(b)
    cfg_changes = {k: v for k, v in changes.items() if k not in ("quorum_owners", "min_cohort", "bounds")}
    if hasattr(base_cfg, "config_epoch"):
        cfg_changes["config_epoch"] = int(epoch)
    cfg = _with_changes(base_cfg, cfg_changes) if cfg_changes else base_cfg
    return cfg, bounds


def _with_changes(cfg: Any, changes: Mapping[str, Any]) -> Any:
    """A copy of the S1b config with `changes` applied (dataclass `replace`,
    else a shallow copy with attributes set); `validate()` when offered."""
    if is_dataclass(cfg):
        from dataclasses import replace as dc_replace
        new = dc_replace(cfg, **changes)
    else:
        new = copy.copy(cfg)
        for k, v in changes.items():
            setattr(new, k, v)
    validate = getattr(new, "validate", None)
    if callable(validate):
        validate()
    return new


def default_holder(fragments: Sequence[int]) -> str:
    """A STABLE lease holder id per home: MESH_TRUNK_SYNCER_HOLDER_ID, else
    the relay host name + the home's lowest fragment id. A restarted syncer
    presents the same id (and its persisted token) so the relay treats it
    as the same holder."""
    env = os.environ.get("MESH_TRUNK_SYNCER_HOLDER_ID", "").strip()
    if env:
        return env
    home = min(int(f) for f in fragments) if fragments else 0
    return f"{socket.gethostname()}:home{home}"


def _write_atomic(path: str, data: bytes) -> None:
    # The temporary name is per thread: fragments that close side by side write the same
    # state files, and two writers sharing one temporary file lose it to each other.
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _ack_summary(ack: Any) -> str:
    if not isinstance(ack, Mapping):
        return "noack"
    return f"replicas={ack.get('replicas')}:errors={len(list(ack.get('replica_errors', ()) or ()))}"


def _lease_refusal(exc: BaseException) -> str:
    """The relay's refusal reason behind a NotLeader-like exception (S3's
    NotLeader(reason, grant) or this module's NotLeader(reason))."""
    reason = getattr(exc, "reason", None)
    if reason is None and exc.args:
        reason = exc.args[0]
    return str(reason or type(exc).__name__)


def lease_from_grant(grant: Any, *, holder: str, now: float) -> Lease:
    """A Lease from what `transport.lease()` / `renew_lease()` returned: a
    bare term (int), a Lease, a mapping or an object with `term` and any
    of holder | holder_id, token, ttl_s | expires_in_s."""
    if isinstance(grant, Lease):
        return Lease(holder=grant.holder or holder, term=int(grant.term), token=grant.token,
                     ttl_s=float(grant.ttl_s), acquired_at=float(now))
    if isinstance(grant, bool):
        raise SyncerError("lease grant without a term")
    is_number = isinstance(grant, (int, float))
    carries = not isinstance(grant, Mapping) and any(hasattr(grant, a) for a in ("token", "ttl_s", "expires_in_s"))
    if is_number and not carries:
        return Lease(holder=holder, term=int(grant), acquired_at=float(now))
    if isinstance(grant, Mapping):
        def get(k, d=None):
            return grant.get(k, d)
    else:
        def get(k, d=None):
            return getattr(grant, k, d)
    term = get("term")
    if term is None and is_number:
        term = int(grant)                    # S3's LeaseGrant: an int (the term) carrying token / ttl attributes
    if term is None:
        raise SyncerError("lease grant without a term")
    who = get("holder")
    if who is None:
        who = get("holder_id", holder)
    ttl = get("ttl_s")
    if ttl is None:
        ttl = get("expires_in_s", 0.0)
    return Lease(holder=str(who), term=int(term), token=str(get("token", "") or ""),
                 ttl_s=float(ttl or 0.0), acquired_at=float(now))


# --------------------------------------------------------------------------
# configuration (section 11: the loop's knobs; merge/outer knobs are S1b's)
# --------------------------------------------------------------------------

def _env_bool(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


_LOOP_ENV = {
    "p1_partial": "MESH_TRUNK_P1_PARTIAL",
    "terminal_drain": "MESH_TRUNK_TERMINAL_DRAIN",
    "terminal_drain_wait_s": "MESH_TRUNK_TERMINAL_DRAIN_WAIT_S",
    "pacing_capacity": "MESH_TRUNK_PACING_CAPACITY",
    "pacing_reference_accum": "MESH_TRUNK_PACING_REFERENCE_ACCUM",
    "pacing_quantile": "MESH_TRUNK_PACING_QUANTILE",
    "density_policy": "MESH_TRUNK_DENSITY_POLICY",
    "small_fleet_cohort": "MESH_TRUNK_SMALL_FLEET_COHORT",
    "declare_nominal": "MESH_TRUNK_DECLARE_NOMINAL",
    "deadline_participation": "MESH_TRUNK_DEADLINE_PARTICIPATION",
    "deadline_misses": "MESH_TRUNK_DEADLINE_MISSES",
    "deadline_successes": "MESH_TRUNK_DEADLINE_SUCCESSES",
    "fragments": "MESH_TRUNK_FRAGMENTS", "H": "MESH_TRUNK_H", "tau": "MESH_TRUNK_TAU",
    "slack_steps": "MESH_TRUNK_SLACK_STEPS", "min_cohort": "MESH_TRUNK_MIN_COHORT",
    "quorum_owners": "MESH_TRUNK_QUORUM_OWNERS", "grace_gamma": "MESH_TRUNK_GRACE_GAMMA",
    "close_budget": "MESH_TRUNK_CLOSE_BUDGET", "absolute_every": "MESH_TRUNK_ABSOLUTE_EVERY",
    "close_margin_s": "MESH_TRUNK_CLOSE_MARGIN_S", "anchored_due": "MESH_TRUNK_ANCHORED_DUE",
    "close_gap_factor": "MESH_TRUNK_CLOSE_GAP_FACTOR", "step_s_target": "MESH_TRUNK_STEP_S_TARGET",
    "slow_cap": "MESH_TRUNK_SLOW_CAP",
    "keep_blobs": "MESH_TRUNK_KEEP_BLOBS", "learner_weight": "MESH_CSRDA_LEARNER_WEIGHT",
    "weight_quality_exp": "MESH_TRUNK_WEIGHT_QUALITY_EXP", "step_s_init": "MESH_TRUNK_STEP_S_INIT",
    "clock_ema_alpha": "MESH_TRUNK_CLOCK_EMA", "max_consecutive_halts": "MESH_TRUNK_MAX_HALTS",
    "live_horizon_periods": "MESH_TRUNK_LIVE_HORIZON_PERIODS", "late_alarm_after": "MESH_TRUNK_LATE_ALARM_AFTER",
    "live_seed_roster": "MESH_TRUNK_LIVE_SEED_ROSTER", "noop_alarm_after": "MESH_TRUNK_NOOP_ALARM_AFTER",
    "ckpt_min_replicas": "MESH_TRUNK_CKPT_MIN_REPLICAS", "ckpt_wait_s": "MESH_TRUNK_CKPT_WAIT_S",
    "lease_reacquire_max": "MESH_TRUNK_LEASE_REACQUIRE_MAX",
    "auto_learners": "MESH_TRUNK_AUTO_LEARNERS", "auto_learner_max_tokens": "MESH_TRUNK_AUTO_LEARNER_MAX_TOKENS",
    "auto_learners_max": "MESH_TRUNK_AUTO_LEARNERS_MAX",
    "dynamic_roster": "MESH_TRUNK_DYNAMIC_ROSTER",
    "evict_silent_periods": "MESH_TRUNK_EVICT_SILENT_PERIODS",
    "live_roster_rounds": "MESH_TRUNK_LIVE_ROSTER_ROUNDS",
    "fold_at_intake": "MESH_TRUNK_FOLD_AT_INTAKE",
    "compact_record_stats": "MESH_TRUNK_COMPACT_RECORD_STATS",
    "max_retained_records": "MESH_TRUNK_MAX_RETAINED_RECORDS",
    "max_seen_offers": "MESH_TRUNK_MAX_SEEN_OFFERS",
    "guard_windows_live_only": "MESH_TRUNK_GUARD_WINDOWS_LIVE_ONLY",
    "paged_ingest": "MESH_TRUNK_PAGED_INGEST",
    "ingest_max_pages": "MESH_TRUNK_INGEST_MAX_PAGES",
    "ingest_max_envelopes": "MESH_TRUNK_INGEST_MAX_ENVELOPES",
    "ingest_max_bytes": "MESH_TRUNK_INGEST_MAX_BYTES",
    "ingest_time_budget_s": "MESH_TRUNK_INGEST_TIME_BUDGET_S",
    "intake_decode_workers": "MESH_TRUNK_INTAKE_DECODE_WORKERS",
    "max_cohort_per_round": "MESH_TRUNK_MAX_COHORT_PER_ROUND",
    "fixed_round_clock_s": "MESH_TRUNK_FIXED_ROUND_CLOCK_S",
    "streaming_intake_decode": "MESH_TRUNK_STREAMING_INTAKE_DECODE",
    "parallel_fragment_close": "MESH_TRUNK_PARALLEL_FRAGMENT_CLOSE",
    "close_workers": "MESH_TRUNK_CLOSE_WORKERS",
    "allow_ownerless_dynamic_roster": "MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER",
    "coverage_spread": "MESH_TRUNK_COVERAGE_SPREAD",
    "coverage_min_strata": "MESH_TRUNK_COVERAGE_MIN_STRATA",
    "initial_round_window_s": "MESH_TRUNK_INITIAL_ROUND_WINDOW_S",
    "quorum_hold_s": "MESH_TRUNK_QUORUM_HOLD_S",
    "exact_publication": "MESH_TRUNK_EXACT_PUBLICATION",
    "router_delta": "MESH_TRUNK_ROUTER_DELTA",
    "publication_direct": "MESH_TRUNK_PUBLICATION_DIRECT",
    "skip_stale_pull": "MESH_TRUNK_SKIP_STALE_PULL",
    "publication_zstd_level": "MESH_TRUNK_PUBLICATION_ZSTD_LEVEL",
}


@dataclass(frozen=True)
class SyncerLoopConfig:
    # InitVar keeps opt-in P1 out of sealed legacy profile default tables.
    p1_partial: InitVar[bool] = False
    pacing_capacity: bool = False
    pacing_reference_accum: int = 24
    pacing_quantile: float = 0.25
    small_fleet_cohort: bool = False
    density_policy: bool = False
    declare_nominal: bool = False
    deadline_participation: bool = True # connected != entitled to delay a round
    learners_non_quorum: bool = False   # two-tier mode: owner=False learners never enter deadline or router quorums
    deadline_misses: int = 3           # consecutive unsuccessful UPDATE rounds
    deadline_successes: int = 2        # consecutive timely committed contributions
    fragments: int = 24                 # MESH_TRUNK_FRAGMENTS
    H: int = 24                         # MESH_TRUNK_H
    tau: int = 2                        # MESH_TRUNK_TAU
    slack_steps: int = 24               # MESH_TRUNK_SLACK_STEPS (default H)
    min_cohort: int = 3                 # MESH_TRUNK_MIN_COHORT
    quorum_owners: int = 1              # MESH_TRUNK_QUORUM_OWNERS (K)
    grace_gamma: float = 0.5            # MESH_TRUNK_GRACE_GAMMA
    close_budget: str = "period"        # MESH_TRUNK_CLOSE_BUDGET: "period" | "period+<seconds>" | seconds
    close_margin_s: float = 0.0         # MESH_TRUNK_CLOSE_MARGIN_S: seconds added to the period budget
    anchored_due: bool = True           # MESH_TRUNK_ANCHORED_DUE: members are due opened_at + H*step_s + margin (install-anchored boxes)
    slow_cap: float = 2.0               # MESH_TRUNK_SLOW_CAP: the hard close waits for the slowest live member up to this x the p50 pace
    # MESH_TRUNK_CLOSE_GAP_FACTOR: consecutive closes on THIS home are spaced at
    # least factor * (H / fragments_here) * step_ema apart, in fragment-id
    # (offset) order. Install-anchored boxes inherit the fragment phase from
    # the close time, so this re-creates and maintains the P=H stagger (one
    # fragment boundary per box step fleet-wide) after any synchronized close
    # (start, resume, backlog); without it every fragment installs at once,
    # 24 boundaries fire on one step and the box's encode/upload drain
    # (~60-120 s) makes it late. 0 = off.
    close_gap_factor: float = 0.0
    # MESH_TRUNK_STEP_S_TARGET: when > 0, records publish THIS as `step_s_p50`
    # (the boxes' accumulation-alignment target) instead of the measured fleet
    # p50. The measured p50 is a moving target: a box's per-step overhead makes
    # a larger micro-batch count look cheaper per micro-batch, every box raises
    # its count, the p50 rises, and the fleet runs away to the ceiling (r3:
    # accum 30 -> 53-60 on every box, 8 -> 13 s steps, 330 s rounds). A fixed
    # target keeps the design cadence (H * target) a fixed point. The round
    # clock still uses the measured reports. 0 = measured p50.
    step_s_target: float = 0.0
    absolute_every: int = 8             # MESH_TRUNK_ABSOLUTE_EVERY (A: checkpoint cadence)
    keep_blobs: int = 8                 # MESH_TRUNK_KEEP_BLOBS
    learner_weight: float = 1.0         # MESH_CSRDA_LEARNER_WEIGHT
    weight_quality_exp: float = 1.0     # MESH_TRUNK_WEIGHT_QUALITY_EXP (q)
    step_s_init: float = 9.25           # MESH_TRUNK_STEP_S_INIT (clock seed: the design period 222 s / H)
    clock_ema_alpha: float = 0.2        # MESH_TRUNK_CLOCK_EMA
    max_consecutive_halts: int = 3      # MESH_TRUNK_MAX_HALTS (circuit breaker)
    live_horizon_periods: float = 2.0   # MESH_TRUNK_LIVE_HORIZON_PERIODS (a member is live within this many periods)
    late_alarm_after: int = 10          # MESH_TRUNK_LATE_ALARM_AFTER (consecutive late versions of a roster member)
    live_seed_roster: bool = True       # MESH_TRUNK_LIVE_SEED_ROSTER (every roster member is expected from the start)
    noop_alarm_after: int = 2           # MESH_TRUNK_NOOP_ALARM_AFTER (consecutive quorum/cohort NOOPs on a fragment)
    ckpt_min_replicas: int = 2          # MESH_TRUNK_CKPT_MIN_REPLICAS (a checkpoint is durable at >= this many replicas)
    ckpt_wait_s: float = 600.0          # MESH_TRUNK_CKPT_WAIT_S (async replication must reach the minimum within this)
    lease_reacquire_max: int = 20       # MESH_TRUNK_LEASE_REACQUIRE_MAX (consecutive re-claim failures before terminal)
    # Roster growth without a roster.json reload (join-any-step, 2026-09-07):
    # MESH_TRUNK_AUTO_LEARNERS=1 admits an envelope from a node NOT in the
    # roster as a LEARNER (never an owner: roles come from roster.json / the
    # ACTIVE assignment only) with the fragment's learner weight, the
    # spare-slot throughput class (MESH_TRUNK_AUTO_LEARNER_MAX_TOKENS; 0 = the
    # roster's largest ceiling) and active_for_mass=False (like a spare: it
    # never widens W_full until a reload declares it). Bounded by
    # MESH_TRUNK_AUTO_LEARNERS_MAX auto-admitted nodes per home (the documented
    # ceiling: per-node record stats and Contributor rows grow O(N)). Default
    # OFF = today's behaviour (unknown node -> not_member).
    auto_learners: bool = False
    auto_learner_max_tokens: int = 0
    auto_learners_max: int = 4096
    ownerless_open_admission: bool = False  # set strictly from sealed RunObject (open_admission & 0 sealed owners)
    dynamic_roster: bool = False
    evict_silent_periods: float = 0.0   # 0 = off unless dynamic_roster (defaults to live_horizon_periods)
    live_roster_rounds: bool = False    # compute round-close missing set & W_full from live roster (closes 7.7/7.9)
    fold_at_intake: bool = False        # fold packets at intake into O(1) accumulators (closes 7.2/7.4)
    compact_record_stats: bool = False  # omit O(N) per-node deadline/nominal dicts from VersionRecord.stats (closes 7.10)
    max_retained_records: int = 0       # 0 = unlimited; >0 caps in-memory records/checkpoints/alarms per fragment
    max_seen_offers: int = 0            # 0 = unlimited (or 262144 when fold_at_intake); >0 bounds SeenLedger.offers (closes 7.11)
    guard_windows_live_only: bool = False   # a fragment checkpoint carries only its own, still comparable, guard windows
    paged_ingest: bool = False          # loop pages until drained or back-pressure cap (closes 7.3)
    ingest_max_pages: int = 32          # max pages per fragment per tick under paged_ingest
    ingest_max_envelopes: int = 4096    # max envelopes per tick under paged_ingest
    ingest_max_bytes: int = 512 * 1024 * 1024  # max payload bytes per tick under paged_ingest
    ingest_time_budget_s: float = 0.0   # 0 = no wall-time cap; >0 yields ingest loop before starving lease/close
    intake_decode_workers: int = 0      # >1 enables bounded parallel hash/decode prefetch pool at intake
    max_cohort_per_round: int = 0       # 0 = uncapped (default); >0 caps merged offers per round via stratified rotation
    fixed_round_clock_s: float = 0.0    # 0 = legacy adaptive H*step_ema clock; >0 closes on short fixed clock
    # TRUNK_COVERAGE.md: identity-derived per-round offer schedule (needs max_cohort_per_round > 0).
    coverage_spread: bool = False
    # Sealed exact_publication (TRUNK_DOWNLINK.md): a version is published as the exact change of the
    # bf16 state when that is smaller than the 4-bit blob. Pub' and its digest do not depend on it.
    exact_publication: bool = False
    # Sealed router_delta (router_avg.delta_publication): the router fragment's version is published as
    # the exact change of its bf16 state instead of the snapshot, when that is smaller. Pub' and its
    # digest do not depend on it.
    router_delta: bool = False
    # Sealed publication_direct (publish.py, exact_delta "direct"; needs exact_publication): the published
    # value is the bf16 value nearest to the exact one, without the 4-bit quantiser in between; every
    # version is an exact delta. This CHANGES Pub' (it is closer to the exact value than before).
    publication_direct: bool = False
    # Sealed skip_stale_pull: in its live loop the home asks its relay not to send the packets of an
    # offer built for a version below the fragment's committed head (it would refuse it stale_version
    # after reading all of it). Replays read every payload as before.
    skip_stale_pull: bool = False
    # Sealed publication_zstd_level (zblob.py): the published blob (standard or exact) goes through
    # zstd at this level when that is smaller. 0 = never. Pub' and its digest do not depend on it.
    publication_zstd_level: int = 0
    # A learner is asked for at most fragments / coverage_min_strata offers per round (0 = no bound).
    coverage_min_strata: int = 0
    # > 0: the adaptive clock's first window is this long instead of H * step_s_init (no effect on the fixed clock).
    initial_round_window_s: float = 0.0
    # > 0 (sealed legacy_trunk_home.quorum_hold_s): a round that reaches its hard close with its cohort
    # met but fewer owner offers than the quorum is kept open for at most this many seconds more and
    # closes as soon as the owner quorum is admitted, instead of committing a NOOP that discards every
    # admitted offer and costs the fragment a whole period. An ownerless update is still never made:
    # when the hold runs out the round closes as the same quorum NOOP as before. 0 = no hold.
    quorum_hold_s: float = 0.0
    streaming_intake_decode: bool = False  # True = skip redundant intake full decode; single-decode at merge
    parallel_fragment_close: bool = False  # True = close ready fragments concurrently across close_workers
    close_workers: int = 0              # 0 = auto (min(4, len(ready))); >0 explicit worker cap for parallel close
    allow_ownerless_dynamic_roster: bool = False  # sealed flag replacing env-only ownerless dynamic roster switch
    terminal_drain: bool = False
    terminal_drain_wait_s: float = 0.0  # 0 = two live hard closes + 120 s

    ENV: ClassVar[Mapping[str, str]] = _LOOP_ENV

    def __post_init__(self, p1_partial: bool) -> None:
        object.__setattr__(self, "p1_partial", bool(p1_partial))
        if self.terminal_drain and not (math.isfinite(self.terminal_drain_wait_s) and self.terminal_drain_wait_s >= 0):
            raise ValueError("terminal_drain_wait_s must be finite and non-negative")
        if self.deadline_misses < 1 or self.deadline_successes < 1:
            raise ValueError("deadline_misses and deadline_successes must be positive")
        if self.H < 1 or self.tau < 0 or self.slack_steps < 0:
            raise ValueError("H >= 1, tau >= 0, slack_steps >= 0")
        if not self.live_horizon_periods > 0.0:
            raise ValueError("live_horizon_periods must be positive")
        allow_ownerless = (
            (
                self.auto_learners
                and os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            or (
                self.dynamic_roster
                and (
                    self.allow_ownerless_dynamic_roster
                    or os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER", "0").strip().lower()
                    in ("1", "true", "yes", "on")
                )
            )
        )
        if int(self.max_cohort_per_round) < 0 or int(self.close_workers) < 0:
            raise ValueError("max_cohort_per_round and close_workers must be non-negative")
        if not (math.isfinite(float(self.fixed_round_clock_s)) and float(self.fixed_round_clock_s) >= 0.0):
            raise ValueError("fixed_round_clock_s must be finite and non-negative")
        if not (math.isfinite(float(self.initial_round_window_s)) and float(self.initial_round_window_s) >= 0.0):
            raise ValueError("initial_round_window_s must be finite and non-negative")
        if not (math.isfinite(float(self.quorum_hold_s)) and 0.0 <= float(self.quorum_hold_s) <= 600.0):
            raise ValueError("quorum_hold_s must be between 0 and 600 seconds")
        if self.coverage_spread and int(self.max_cohort_per_round) <= 0:
            raise ValueError("coverage_spread needs max_cohort_per_round > 0")
        if not 0 <= int(self.publication_zstd_level) <= 19:
            raise ValueError("publication_zstd_level must be 0 (off) or a zstd level 1..19")
        if int(self.coverage_min_strata) < 0 or (int(self.coverage_min_strata) > 0 and not self.coverage_spread):
            raise ValueError("coverage_min_strata must be non-negative and needs coverage_spread")
        if self.min_cohort < 1 or (self.quorum_owners < 0 if allow_ownerless else self.quorum_owners < 1):
            raise ValueError("min_cohort >= 1, quorum_owners >= 1 (an ownerless update is never admissible)")
        if self.auto_learners and self.dynamic_roster:
            raise ValueError("auto_learners cannot be combined with dynamic_roster (fail-open)")
        if not (math.isfinite(float(self.evict_silent_periods)) and float(self.evict_silent_periods) >= 0.0):
            raise ValueError("evict_silent_periods must be finite and non-negative")
        if int(self.max_retained_records) < 0 or int(self.max_seen_offers) < 0:
            raise ValueError("max_retained_records and max_seen_offers must be non-negative")
        if int(self.ingest_max_pages) < 1 or int(self.ingest_max_envelopes) < 1 or int(self.ingest_max_bytes) < 1:
            raise ValueError("ingest_max_pages, ingest_max_envelopes, ingest_max_bytes must be >= 1")
        if int(self.intake_decode_workers) < 0 or not (math.isfinite(float(self.ingest_time_budget_s)) and float(self.ingest_time_budget_s) >= 0.0):
            raise ValueError("bad intake_decode_workers or ingest_time_budget_s")
        if self.absolute_every < 1 or self.keep_blobs < 1:
            raise ValueError("absolute_every >= 1, keep_blobs >= 1")
        if self.max_consecutive_halts < 1 or self.late_alarm_after < 1 or self.noop_alarm_after < 1:
            raise ValueError("max_consecutive_halts >= 1, late_alarm_after >= 1, noop_alarm_after >= 1")
        if self.ckpt_min_replicas < 0 or self.lease_reacquire_max < 1 or not self.ckpt_wait_s > 0.0:
            raise ValueError("ckpt_min_replicas >= 0, lease_reacquire_max >= 1, ckpt_wait_s > 0")
        if self.auto_learner_max_tokens < 0 or self.auto_learners_max < 1:
            raise ValueError("auto_learner_max_tokens >= 0, auto_learners_max >= 1")
        if isinstance(self.close_budget, str) and self.close_budget.startswith("period+"):
            extra = float(self.close_budget[len("period+"):])
            object.__setattr__(self, "close_margin_s", float(self.close_margin_s) + extra)
            object.__setattr__(self, "close_budget", "period")
        if not (float(self.close_margin_s) >= 0.0 and math.isfinite(float(self.close_margin_s))):
            raise ValueError("close_margin_s must be a finite non-negative number of seconds")
        if not (0.0 <= float(self.close_gap_factor) <= 1.0):
            raise ValueError("close_gap_factor must be in [0, 1]")
        if not 0 <= self.pacing_quantile <= 1:
            raise ValueError("pacing quantile must be in [0, 1]")
        if self.pacing_reference_accum < 1:
            raise ValueError("pacing reference accumulation must be positive")
        if self.pacing_capacity and self.step_s_target > 0:
            raise ValueError("capacity pacing cannot use a fixed target")
        if not (float(self.step_s_target) >= 0.0 and math.isfinite(float(self.step_s_target))):
            raise ValueError("step_s_target must be a finite non-negative number of seconds (0 = measured p50)")
        if self.close_budget != "period":
            budget = float(self.close_budget)
            if not (budget > 0.0 and math.isfinite(budget)):
                raise ValueError("close_budget is 'period' or positive seconds")
            object.__setattr__(self, "close_budget", str(budget))

    @property
    def close_budget_value(self) -> float | str:
        return "period" if self.close_budget == "period" else float(self.close_budget)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "SyncerLoopConfig":
        env = os.environ if env is None else env
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            var = _LOOP_ENV.get(f.name)
            if var is None or var not in env:
                continue
            if f.name == "terminal_drain_wait_s" and not _env_bool(env.get(_LOOP_ENV["terminal_drain"], "0")):
                continue
            raw = env[var]
            if isinstance(f.default, bool):
                kwargs[f.name] = _env_bool(raw)
            elif isinstance(f.default, int):
                kwargs[f.name] = int(raw)
            elif isinstance(f.default, float):
                kwargs[f.name] = float(raw)
            else:
                kwargs[f.name] = str(raw)
        p1_var = _LOOP_ENV["p1_partial"]
        if p1_var in env:
            kwargs["p1_partial"] = _env_bool(env[p1_var])
        if "slack_steps" not in kwargs and "H" in kwargs:
            kwargs["slack_steps"] = int(kwargs["H"])
        return cls(**kwargs)

    def to_dict(self) -> dict:
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        # Preserve the legacy config digest (and record bytes) when the
        # opt-in features are disabled.
        if not self.small_fleet_cohort:
            result.pop("small_fleet_cohort")
        if not self.terminal_drain:
            result.pop("terminal_drain")
            result.pop("terminal_drain_wait_s")
        if not self.dynamic_roster:
            result.pop("dynamic_roster")
        if float(self.evict_silent_periods) == 0.0:
            result.pop("evict_silent_periods")
        if not self.live_roster_rounds:
            result.pop("live_roster_rounds")
        if not self.fold_at_intake:
            result.pop("fold_at_intake")
        if not self.compact_record_stats:
            result.pop("compact_record_stats")
        if int(self.max_retained_records) == 0:
            result.pop("max_retained_records")
        if int(self.max_seen_offers) == 0:
            result.pop("max_seen_offers")
        if not self.guard_windows_live_only:
            result.pop("guard_windows_live_only")
        if not self.paged_ingest:
            for k in ("paged_ingest", "ingest_max_pages", "ingest_max_envelopes", "ingest_max_bytes", "ingest_time_budget_s", "intake_decode_workers"):
                result.pop(k, None)
        if int(self.max_cohort_per_round) == 0:
            result.pop("max_cohort_per_round", None)
        if float(self.fixed_round_clock_s) == 0.0:
            result.pop("fixed_round_clock_s", None)
        if not self.coverage_spread:
            result.pop("coverage_spread", None)
        if not self.exact_publication:
            result.pop("exact_publication", None)
        if not self.router_delta:
            result.pop("router_delta", None)
        if not self.publication_direct:
            result.pop("publication_direct", None)
        if not self.skip_stale_pull:
            result.pop("skip_stale_pull", None)
        if int(self.publication_zstd_level) == 0:
            result.pop("publication_zstd_level", None)
        if int(self.coverage_min_strata) == 0:
            result.pop("coverage_min_strata", None)
        if float(self.initial_round_window_s) == 0.0:
            result.pop("initial_round_window_s", None)
        if float(self.quorum_hold_s) == 0.0:
            result.pop("quorum_hold_s", None)
        if not self.streaming_intake_decode:
            result.pop("streaming_intake_decode", None)
        if not self.parallel_fragment_close:
            result.pop("parallel_fragment_close", None)
        if int(self.close_workers) == 0:
            result.pop("close_workers", None)
        if not self.allow_ownerless_dynamic_roster:
            result.pop("allow_ownerless_dynamic_roster", None)
        if self.p1_partial:
            result["p1_partial"] = True
        return result

# S1b knob names whose env variable is not MESH_TRUNK_<UPPER>.
_S1B_ENV_SPECIAL = {"memory_mode": "MESH_TRUNK_MEMORY", "learner_weight": "MESH_CSRDA_LEARNER_WEIGHT"}


def syncer_config_from_env(config_cls=None, env: Mapping[str, str] | None = None):
    """Build S1b's SyncerConfig from the section-11 environment. If the
    class has its own `from_env`, that wins. Otherwise every dataclass field
    with a scalar default (bool/int/float/str) is read from
    MESH_TRUNK_<FIELD_UPPER> (memory_mode <- MESH_TRUNK_MEMORY, learner_weight
    <- MESH_CSRDA_LEARNER_WEIGHT); schedule-typed fields (tuples) are left to
    the class's default and reported in `.raw_env` when a plain object is
    used. Returns None when no config class is available."""
    env = os.environ if env is None else env
    config_cls = SyncerConfig if config_cls is None else config_cls
    if config_cls is None:
        return None
    if hasattr(config_cls, "from_env"):
        return config_cls.from_env(env)
    if not is_dataclass(config_cls):
        return config_cls()
    kwargs: dict[str, Any] = {}
    for f in fields(config_cls):
        var = _S1B_ENV_SPECIAL.get(f.name, "MESH_TRUNK_" + f.name.upper())
        if var not in env:
            continue
        raw = env[var]
        default = f.default
        if isinstance(default, bool):
            kwargs[f.name] = _env_bool(raw)
        elif isinstance(default, int):
            kwargs[f.name] = int(raw)
        elif isinstance(default, float):
            kwargs[f.name] = float(raw)
        elif isinstance(default, str) or default is None:
            kwargs[f.name] = str(raw)
        else:
            logger.warning("syncer config: %s=%r left to %s's own parser", var, raw, config_cls.__name__)
    return config_cls(**kwargs)


def _config_dict(cfg) -> dict:
    """JSON-safe view of a config object for the env digest."""
    if cfg is None:
        return {}
    if hasattr(cfg, "to_dict"):
        d = cfg.to_dict()
    elif is_dataclass(cfg):
        d = {f.name: getattr(cfg, f.name) for f in fields(cfg)}
    else:
        d = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
    out = {}
    for k, v in sorted(d.items()):
        # The gated rule is the pre-D5 default; keep its legacy env digest.
        if k == "outer_momentum_rule" and v == "gated":
            continue
        # The library arithmetic is the default of every run made before the key: keep its digest.
        if k == "outer_arithmetic" and v == 0:
            continue
        if isinstance(v, (bool, int, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, float):
            out[str(k)] = v if math.isfinite(v) else repr(v)
        else:
            out[str(k)] = repr(v)
    return out


def default_code_version() -> str:
    """MESH_CODE_VERSION, else the git HEAD short sha of this tree, else
    "unknown"."""
    v = os.environ.get("MESH_CODE_VERSION", "").strip()
    if v:
        return v
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        git = os.path.join(here, ".git")
        if os.path.isdir(git):
            try:
                with open(os.path.join(git, "HEAD"), "r", encoding="utf-8") as fh:
                    head = fh.read().strip()
                if head.startswith("ref:"):
                    ref = head.split(None, 1)[1]
                    with open(os.path.join(git, ref), "r", encoding="utf-8") as fh:
                        head = fh.read().strip()
                return head[:12] or "unknown"
            except OSError:
                return "unknown"
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return "unknown"


# --------------------------------------------------------------------------
# transport protocol
# --------------------------------------------------------------------------

CHECKPOINT_PAYLOAD_NAMES = ("pub", "u", "controller", "meta")

# Commit retries of one in-flight record before the home is declared lost.
MAX_COMMIT_RETRIES = 16
# Refusal reasons at commit that mean the lease / term is gone (re-claim).
_LEASE_REFUSALS = ("lease", "held", "stale_term", "term", "lease_lost", "not_leader", "token", "expired")
# Refusal reasons at commit that no retry can fix (the record itself is
# unacceptable to the home): drop it, alarm, reopen the round.
_PERMANENT_REFUSALS = ("packets_missing", "malformed", "payload_mismatch", "blob_missing", "digest", "sealed", "checkpoint_required")


def _is_lease_failure(exc: BaseException) -> bool:
    if type(exc).__name__ == "NotLeader":
        return True
    reason = _lease_refusal(exc).lower()
    return any(word in reason for word in _LEASE_REFUSALS)


def _is_retryable_lease_transport_error(exc: BaseException) -> bool:
    """Availability loss is not proof that this holder's lease is invalid.

    RelaySyncerTransport preserves the original gRPC exception as its cause.
    Keep explicit refusal/authentication/schema failures outside this path.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    cause = exc.__cause__
    code = getattr(cause, "code", None)
    if callable(code):
        try:
            name = getattr(code(), "name", "")
            return name in {"UNAVAILABLE", "DEADLINE_EXCEEDED", "CANCELLED", "RESOURCE_EXHAUSTED"}
        except Exception:
            return False
    # Older transport wrappers retain the status string but not its cause.
    if type(exc).__name__ == "TrunkTransportError":
        status = str(exc).partition(": ")[2].partition(":")[0]
        return status in {"UNAVAILABLE", "DEADLINE_EXCEEDED", "CANCELLED", "RESOURCE_EXHAUSTED"}
    return False


def _is_permanent_refusal(exc: BaseException) -> bool:
    reason = _lease_refusal(exc).lower()
    return any(word in reason for word in _PERMANENT_REFUSALS)


class SyncerTransport(Protocol):
    """S3: RelaySyncerTransport. `publish` MUST make the blob durable before
    the record and the record before exposing the head (section 4.3). A
    transport may instead expose the fine-grained trio `put_blob(fragment_id,
    version, cid, blob)`, `put_record(record, committed=False, lease=)` and
    `commit_record(record, lease=)`; the syncer then drives the order itself
    and swaps its state only after the durable head.

    Cross-track contract (review findings 6, 7, 10):
      lease(fragment_ids) -> term | grant(holder, term, token, ttl_s)
      renew_lease(credentials, fragment_ids) -> grant         (optional; same term)
      publish / put_record / commit_record accept lease=credentials {holder, term, token};
          the relay's commit CAS requires the exact triple and an unexpired lease
      version_state(fragment_id, version) -> {outcome: absent|uncommitted|committed,
          record_hash: VersionRecord.hash, ...}                (reconcile after a lost reply)
      put_checkpoint(ckpt, payloads keyed by CHECKPOINT_PAYLOAD_NAMES) returns only once the
          required replicas acknowledged; retain_until is honoured only against such a checkpoint
    """

    def pull_envelopes(
        self, fragment_ids: Sequence[int], since_seq: int,
    ) -> list[tuple[int, Envelope, Mapping[tuple[str, str], bytes]]]: ...

    def publish(self, record: VersionRecord, blob: bytes | None) -> None: ...

    def put_checkpoint(self, ckpt: Checkpoint, payloads: Mapping[str, bytes]) -> None: ...

    def lease(self, fragment_ids: Sequence[int]) -> int: ...

    def retain_until(self, fragment_id: int, version: int) -> None: ...


# --------------------------------------------------------------------------
# controller-state codec (opaque S1b object -> bytes)
# --------------------------------------------------------------------------

_CTL_JSON = b"CTLJ"
_CTL_DATA = b"CTLD"
_CTL_PICKLE = b"CTLP"
# The one pickle payload an honest writer could have produced for a controller that is not an
# object (a home without the controller module wrote ``None``). It is recognised by comparing
# bytes; nothing is ever unpickled.
_CTL_PICKLED_NONE = _CTL_PICKLE + b"\x80\x04N."
_CTL_STATE_CLASS = "mesh.runtime.trunk_syncer.outer:ControllerState"


def _ctl_class_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _ctl_plain(value: Any, depth: int = 0) -> bool:
    """JSON data that reads back equal: None, bool, int, finite float, str, list, dict with str keys."""
    if depth > 32:
        return False
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_ctl_plain(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _ctl_plain(v, depth + 1) for k, v in value.items())
    return False


class DefaultControllerCodec:
    """Controller state <-> bytes with a FIXED schema. A checkpoint's controller payload is read
    from a relay and nothing signs it (its cid is in the same unsigned row), so the decoder treats
    it as hostile input: it never unpickles and never imports or looks up anything the payload
    names.

    ``CTLJ``: ``{"cls": <name>, "state": <dict>}`` for a controller class. The name is compared
    with a table held in code (the trunk controller, plus classes a caller passes to the
    constructor); the bytes for the trunk controller are what they always were.
    ``CTLD``: plain JSON data (None, numbers, strings, lists, dicts with string keys) for
    controllers that are not objects.
    ``CTLP`` (pickle) is refused, except the constant bytes of a pickled ``None``.
    An object that could not be read back is refused at encode: there is no fallback to pickle."""

    MAX_BYTES = 16 * 1024 * 1024

    def __init__(self, classes: Iterable[type] = ()) -> None:
        self._classes: dict[str, type] = {}
        for cls in classes:
            if not (isinstance(cls, type) and hasattr(cls, "to_dict") and callable(getattr(cls, "from_dict", None))):
                raise SyncerError("controller class must offer to_dict() and classmethod from_dict()")
            self._classes[_ctl_class_name(cls)] = cls

    def _class_for(self, name: Any) -> type | None:
        if not isinstance(name, str):
            return None
        cls = self._classes.get(name)
        if cls is None and name == _CTL_STATE_CLASS:
            from mesh.runtime.trunk_syncer.outer import ControllerState   # a fixed import, never one the payload chose
            cls = ControllerState
        return cls

    def encode(self, ctl: Any) -> bytes:
        if ctl is not None and hasattr(ctl, "to_dict") and hasattr(type(ctl), "from_dict"):
            name = _ctl_class_name(type(ctl))
            if self._class_for(name) is not type(ctl):
                raise SyncerError(f"controller class {name} is not one this codec can read back")
            try:
                return _CTL_JSON + canonical_json({"cls": name, "state": ctl.to_dict()})
            except (TypeError, ValueError) as exc:
                raise SyncerError(f"controller state of {name} is not canonical JSON: {exc}") from None
        if not _ctl_plain(ctl):
            raise SyncerError(f"controller of type {type(ctl).__name__} has no fixed encoding (plain JSON data or a known class)")
        return _CTL_DATA + canonical_json({"data": ctl})

    def decode(self, data: bytes) -> Any:
        data = bytes(data)
        if len(data) > self.MAX_BYTES:
            raise SyncerError("controller payload too large")
        if data == _CTL_PICKLED_NONE:
            return None
        if data.startswith(_CTL_PICKLE):
            raise SyncerError("pickled controller payload refused")
        if not (data.startswith(_CTL_JSON) or data.startswith(_CTL_DATA)):
            raise SyncerError("unknown controller payload")
        import json
        try:
            doc = json.loads(data[4:].decode("utf-8"))
        except (ValueError, RecursionError) as exc:      # UnicodeDecodeError is a ValueError
            raise SyncerError(f"malformed controller payload: {type(exc).__name__}") from None
        if not isinstance(doc, dict):
            raise SyncerError("malformed controller payload: not an object")
        if data.startswith(_CTL_DATA):
            if set(doc) != {"data"} or not _ctl_plain(doc["data"]):
                raise SyncerError("malformed controller payload: data")
            return doc["data"]
        if set(doc) != {"cls", "state"} or not isinstance(doc["state"], dict):
            raise SyncerError("malformed controller payload: class form")
        cls = self._class_for(doc["cls"])
        if cls is None:
            raise SyncerError("controller payload names a class this codec does not know")
        try:
            out = cls.from_dict(doc["state"])
        except Exception as exc:  # noqa: BLE001 - whatever a malformed state raises is one refusal
            raise SyncerError(f"malformed controller state: {type(exc).__name__}") from None
        if type(out) is not cls:
            raise SyncerError("malformed controller state: wrong type")
        return out


# --------------------------------------------------------------------------
# fragment state
# --------------------------------------------------------------------------

def pub_digest(pub: torch.Tensor, views: Any = None) -> str:
    """THE digest of a Pub vector: S1b's `publish.publication_digest` (==
    S2's `FragmentLayout.digest`, per-key slices of the flat vector); with
    no views, the whole vector under the name "pub"."""
    try:
        from mesh.runtime.trunk_syncer.publish import publication_digest
    except ImportError:  # pragma: no cover - S1b absent
        return fragment_digest_of({"pub": pub.detach().reshape(-1)})
    return publication_digest(pub, views if views else None)


def default_controller(fragment_id: int) -> Any:
    """S1b's ControllerState for a fresh fragment (None when S1b is absent)."""
    try:
        from mesh.runtime.trunk_syncer.outer import ControllerState
    except ImportError:  # pragma: no cover - S1b absent
        return None
    return ControllerState(fragment_id=int(fragment_id))


@dataclass
class FragmentSyncState:
    """Everything the syncer holds for one home fragment (section 2)."""
    fragment_id: int
    version: int
    digest: str
    pub: torch.Tensor                     # bf16 master == published state
    u: dict[str, torch.Tensor]            # per class velocity, fp32
    ctl: Any                              # controller state (S1b), opaque here
    halts: int = 0                        # consecutive halts (circuit breaker)
    stopped: bool = False
    sealed: bool = False                  # FINAL record published: no round, no offer
    rms_window: deque = field(default_factory=lambda: deque(maxlen=24))
    views: Any = field(default=None, repr=False, compare=False)   # cls -> FragmentClassView (digest geometry)
    meta: dict = field(default_factory=dict, repr=False, compare=False)   # restored checkpoint meta (config history, safety)
    publication_residual: torch.Tensor | None = field(default=None, repr=False, compare=False)
    # direction-persistence telemetry (persistence.py): cls -> ClassPersistence; never checkpointed or digested
    persist: dict = field(default_factory=dict, repr=False, compare=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @classmethod
    def genesis(
        cls, fragment_id: int, pub: torch.Tensor, *, classes: Sequence[str] = CLASSES,
        ctl: Any = None, digest: str | None = None, views: Any = None,
    ) -> "FragmentSyncState":
        pub = pub.detach()
        u = {c: torch.zeros(pub.shape, dtype=torch.float32) for c in sorted(classes)}
        return cls(
            fragment_id=int(fragment_id), version=0,
            digest=str(digest) if digest else pub_digest(pub, views),
            pub=pub, u=u, ctl=ctl if ctl is not None else default_controller(fragment_id), views=views,
        )

    def digests(self, ctl_codec: Any = None) -> dict:
        """Content digests of the replayable state (the golden-replay key and
        the harness's restart check): the record digest of Pub, the digest of
        its bytes, of the per-class velocities and of the controller state,
        plus the version. Stable keys: pub, pub_bytes, u, controller, version."""
        codec = ctl_codec or DefaultControllerCodec()
        return {
            "pub": self.digest,
            "pub_bytes": pub_digest(self.pub, self.views),
            "u": fragment_digest_of(dict(self.u)),
            "controller": cid_of(codec.encode(self.ctl)),
            "version": int(self.version),
            **({'publication_residual': fragment_digest_of({'R': self.publication_residual})}
               if self.publication_residual is not None else {}),
        }


_AUTH_NOT_CHECKED = object()     # intake: the offer authentication hook has not been asked about this envelope yet


class _RejectedRows(dict):
    """A round's refused offers: (node, incarnation, offer_id) -> (Envelope, reason). Every row is
    written into the version record, so the table is bounded: at most ``max_per_node`` rows name
    one node (a learner that re-sends under ever new slots cannot fill the record with its own
    refusals); rows beyond that are counted in ``capped`` and not kept. The offer ids are kept
    beside the rows so "already refused" is a set lookup, not a scan."""

    __slots__ = ("offer_ids", "per_node", "unauthenticated", "capped", "max_per_node")

    def __init__(self, max_per_node: int = 0) -> None:
        super().__init__()
        self.offer_ids: set = set()
        self.per_node: dict[int, int] = {}
        self.unauthenticated = 0
        self.capped = 0
        self.max_per_node = int(max_per_node)

    def __setitem__(self, key, value) -> None:
        if key not in self:
            node = int(key[0])
            n = self.per_node.get(node, 0)
            if self.max_per_node > 0 and n >= self.max_per_node:
                self.capped += 1
                return
            self.per_node[node] = n + 1
            self.offer_ids.add(key[2])
        super().__setitem__(key, value)


@dataclass
class _Admitted:
    env: Envelope
    packets: dict[str, tuple[bytes, bytes]]        # cls -> (fresh, debt)
    stats: dict[str, Mapping[str, float]]          # cls -> lane stats
    owner: bool
    weight: float                                  # w_i (section 4.1)
    guard_intake_scale: float = 1.0                # update guards: the reputation factor in force when the offer arrived (already in `weight`)


@dataclass
class _Round:
    version: int                                   # the head version this round merges against
    fragment_id: int = -1
    admitted: dict = field(default_factory=dict)   # offer_id -> _Admitted (arrival order)
    standby: dict = field(default_factory=dict)    # offer_id -> _Admitted (outside primary stratum; backfill at close)
    primary_stratum: set = field(default_factory=set)  # reserved node_ids for stratified rotation (max_cohort_per_round)
    cov_m: int = 0                                 # coverage_spread: strata count of this round (0 = schedule off)
    cov_rot: int = 0                               # coverage_spread: first version of this round's rotation
    cov_salt: str = ""                             # coverage_spread: record digest of that version
    cov_started: float = 0.0                       # coverage_spread: when this home opened that rotation
    unscheduled: set = field(default_factory=set)  # coverage_spread: standby offer ids outside the schedule
    cov_arrivals: set = field(default_factory=set) # coverage_spread: node ids whose scheduled offer reached this round
    rejected: dict = field(default_factory=lambda: _RejectedRows(TrunkSyncer.MAX_REJECTED_ROWS_PER_NODE))   # (node, inc, offer_id) -> (Envelope, reason)
    accumulator: Any = None                        # IncrementalRoundAccumulator when fold_at_intake=True
    open_seq: int = 0                              # ingest seq when round opened (for rare eviction rebuild)
    # update guards: offers a guard refused INSIDE the merge that were still in the cohort of the fold the
    # round was closed with (offer_id -> reputation factor at arrival): they count as cohort evidence
    guard_cohort_refused: dict = field(default_factory=dict)


def _stratum_mix(fragment_id: int, version: int, node_id: int) -> int:
    """Deterministic tie-breaker for stratified rotation (never first-come)."""
    import hashlib
    digest = hashlib.blake2b(
        f"stratum:{int(fragment_id)}:{int(version)}:{int(node_id)}".encode("ascii"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big")


@dataclass
class _Candidate:
    """Candidate buffers of one UPDATE (section 4.3); nothing here touches
    the fragment state until commit."""
    merges: dict
    steps: dict
    publication: Any
    ctl_new: Any
    delta: dict = field(default_factory=dict)
    halt: str | None = None
    persist_next: dict | None = None        # persistence telemetry commit plan (folded in at commit)
    persist_stats: dict = field(default_factory=dict)
    persist_half_life: float = 0.0
    phase_timings: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# engine: the deterministic merge -> outer -> publish -> validate sequence
# --------------------------------------------------------------------------

def _tensor_norm(t, fixed_order: bool = False) -> float | None:
    """A norm for the record's statistics. `fixed_order` (sealed outer_arithmetic = 1): the fixed-order
    double precision sum, the same bytes on every host; otherwise the library's single precision norm."""
    if isinstance(t, torch.Tensor):
        if fixed_order:
            from mesh.runtime.trunk_syncer.merge import f64_norm as _f64_norm
            return _f64_norm(t.detach().float())
        return float(torch.linalg.vector_norm(t.detach().float()).item())
    return None


def _num(v) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        f = float(v.item())
        return f if math.isfinite(f) else None
    return None


def _flatten(prefix: str, mapping, out: dict) -> None:
    if not isinstance(mapping, Mapping):
        return
    for k, v in mapping.items():
        f = _num(v)
        if f is not None:
            out[f"{prefix}{k}"] = f
        elif isinstance(v, Mapping):
            _flatten(f"{prefix}{k}.", v, out)


# Every record carries the FULL stats key set (0.0 when not applicable) so
# consumers (boxes, the soak checker, dashboards) never branch on presence.
RECORD_STAT_KEYS = (
    "owners", "n_admitted", "n_rda", "n_rejected", "close_early", "grace_s", "waited_s", "period_s",
    "service_s", "step_s_p50", "late_fraction", "live_members", "late_members", "pending_members",
    "w_full", "zero_update", "final", "halt_consecutive", "agg_finite", "agg_rms", "agg_max_abs",
    "cumulative_rms", "r0", "xs", "config_epoch",
)
CLASS_STAT_KEYS = (
    "cons", "N", "amp", "mass", "rho", "n_admitted", "n_nonzero", "n_rda", "density", "radial_excess",
    "qbar_norm", "F_norm", "Dd_norm", "s_debt", "M_norm", "D_exact_norm", "u_norm", "mu_eff", "xs", "r0",
    *_persistence.STAT_KEYS,
)


def base_record_stats(classes: Sequence[str] = CLASSES) -> dict[str, float]:
    out = {k: 0.0 for k in RECORD_STAT_KEYS}
    for cls in classes:
        for k in CLASS_STAT_KEYS:
            out[f"{cls}.{k}"] = 0.0
    return out


class SyncerEngine:
    """merge_class -> outer_step -> publish on candidate buffers, then the
    offline-bounds validation. Shared by the live loop and `replay` so both
    run the same calls in the same order."""

    def __init__(
        self, *, cfg, bounds: Bounds, merge_fn: Callable | None = None,
        outer_fn: Callable | None = None, publish_fn: Callable | None = None,
        install_fn: Callable | None = None, update_guards: Any = None,
    ) -> None:
        self.cfg = cfg
        self.bounds = bounds
        self._merge = merge_fn
        self._outer = outer_fn
        self._publish = publish_fn
        self._install = install_fn
        self.update_guards = update_guards
        self.exact_publication = ""        # sealed exact_publication: "auto" on a live home (publish.py)
        self.router_delta = ""             # sealed router_delta: "auto" on a live home (router_avg.py)
        self.router_gate_bf16 = False      # sealed router_gate_bf16: set on a live home (router_avg.gate_bf16_publication)
        self.router_additive = ""          # sealed router_additive: the rule's mode on a live home (router_avg.additive_publication)
        self.publication_zstd_level = 0    # sealed publication_zstd_level: set on a live home (zblob.py)
        self.publication_zstd_library = "" # sealed publication_zstd_library: set on a live home (zblob.py)
        self.persist_half_life = _persistence.half_life(strict=False)   # MESH_TRUNK_PERSIST_HALF_LIFE (telemetry only)

    @property
    def install_fn(self) -> Callable | None:
        """S1b's `install` (the box-side contract) used to re-derive Pub'
        from the blob and byte-compare it; None disables the check."""
        if self._install is not None:
            return self._install
        try:
            from mesh.runtime.trunk_syncer.install import install
        except ImportError:  # pragma: no cover - S1b absent
            return None
        self._install = install
        return install

    @property
    def merge_fn(self) -> Callable:
        return self._merge or _resolve("merge_class")

    @property
    def outer_fn(self) -> Callable:
        return self._outer or _resolve("outer_step")

    @property
    def publish_fn(self) -> Callable:
        return self._publish or _resolve("publish")

    def compute(self, st: FragmentSyncState, cohort: Cohort | None, *, version: int, views: Mapping[str, Any] | None,
                w_full: float | None = None, cfg: Any = None, bounds: Bounds | None = None,
                step_scale: float = 1.0, controls: Mapping[str, Any] | None = None,
                controls_sequence: int = 0, premerged: Mapping[str, Any] | None = None,
                exact_publication: str | None = None, zstd_level: int | None = None) -> _Candidate:
        """Section 4.2 + 4.3 on a COPY of the controller state; classes in
        sorted order; a class nobody sent is skipped (its u is untouched).
        `w_full` (the roster constant behind `mass`) defaults to the
        controller state's; it is recorded so replay can pin it. `cfg` /
        `bounds` override the engine's (per-fragment config epochs).
        `step_scale` < 1 scales every class's exposed update (D_exact, M)
        before publication: the first post-switch step guard; recorded in
        the record so replay applies the same scale.
        `controls` (class -> `OuterMomentumControl`, runtime_controls.py)
        is the operator's diagnostic momentum override: passed to the outer
        step ONLY for a class that has one (None = the validated call, bit
        for bit), pinned into the record (`rc.<cls>.*`, `rc.sequence`) so
        replay re-applies the identical override, and logged
        `runtime_controls_override=outer_momentum ...` at EVERY application."""
        cfg = self.cfg if cfg is None else cfg
        bounds = self.bounds if bounds is None else bounds
        _sealed_bounds = getattr(self, "sealed_aggregate_bounds", None)
        if _sealed_bounds:
            # Sealed aggregate bounds (trunk_authority.sealed_aggregate_bounds; set by the home from the
            # verified run object): they are what publish and validate judge, whatever bounds object a
            # file or a runtime change put in front of this call.
            import dataclasses as _dc
            bounds = _dc.replace(bounds, **_sealed_bounds)
            if any(getattr(cfg, _k, _v) != _v for _k, _v in _sealed_bounds.items()):
                cfg = _dc.replace(cfg, **_sealed_bounds)      # publish reads the window from the configuration
        views = dict(views) if views else {}
        if set(views) == {"router_avg"}:
            if self.update_guards is not None:
                publication = self.update_guards.publish_router_mean(st.pub, cohort, views, version)
            elif getattr(cohort, "router_pins", None):
                # the replay of a guarded router round: the mean the guards published, from the record's pins
                from mesh.runtime.trunk_syncer.router_avg import publish_pinned_mean
                publication = publish_pinned_mean(st.pub, cohort, views, version, cohort.router_pins)
            else:
                from mesh.runtime.trunk_syncer.router_avg import publish_mean
                publication = publish_mean(st.pub, cohort, views, version)
            # Sealed router_delta: the blob form of a live publication is the engine's setting; a replay
            # passes the form its record names (the same argument the other fragments use).
            _r_mode = self.router_delta if exact_publication is None else exact_publication
            # Sealed router_gate_bf16: the published gates of an fp32 family are bf16 values. Live: the
            # engine's setting; a replay: the mode its record names carries "+g16" (_exact_mode_of_record).
            _r_g16 = self.router_gate_bf16 if exact_publication is None else str(exact_publication).endswith("+g16")
            if isinstance(_r_mode, str) and _r_mode.endswith("+g16"):
                _r_mode = _r_mode[:-4]
            # Sealed router_additive: the gate weights as a sparse additive update with a home remainder. Live:
            # the engine's rule; a replay: the rule its record names ("+ra=<mode>", _exact_mode_of_record).
            _r_add = self.router_additive if exact_publication is None else ""
            if isinstance(exact_publication, str) and "+ra=" in exact_publication:
                _r_mode, _r_add = exact_publication.split("+ra=", 1)
            if _r_add:
                from mesh.runtime.trunk_syncer import pub_additive as _pa_r
                from mesh.runtime.trunk_syncer.router_avg import additive_publication
                _r_z = int(self.publication_zstd_level if zstd_level is None else zstd_level)
                publication = additive_publication(
                    st.pub, publication, views, residual=st.publication_residual, rule=_pa_r.parse_mode(_r_add),
                    fragment_id=cohort.fragment_id, version=version, zstd_level=_r_z,
                    zstd_library=self.publication_zstd_library if _r_z > 0 else "")
                _r_g16, _r_mode = False, "off"
            if _r_g16:
                from mesh.runtime.trunk_syncer.router_avg import gate_bf16_publication
                publication = gate_bf16_publication(publication, views, fragment_id=cohort.fragment_id, version=version)
            if _r_mode in ("auto", "force"):
                from mesh.runtime.trunk_syncer.router_avg import delta_publication
                _r_z = int(self.publication_zstd_level if zstd_level is None else zstd_level)
                publication = delta_publication(st.pub, publication, mode=_r_mode, zstd_level=_r_z,
                                                zstd_library=self.publication_zstd_library if _r_z > 0 else "")
            cand = _Candidate(merges={}, steps={}, publication=publication, ctl_new=copy.deepcopy(st.ctl))
            cand.delta, cand.halt = self.validate(
                st, publication, bounds=bounds, fixed_order=int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1)
            if int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1:
                cand.delta["outer_arithmetic"] = float(int(cfg.outer_arithmetic))
            return cand
        ctl_new = copy.deepcopy(st.ctl)
        if w_full is not None and ctl_new is not None and hasattr(ctl_new, "w_full"):
            ctl_new.w_full = float(w_full)
        w_full = float(w_full if w_full is not None else (getattr(ctl_new, "w_full", 0.0) or 0.0))
        merges: dict[str, Any] = {}
        steps: dict[str, Any] = {}
        t_merge_s = 0.0
        t_fetch_s = 0.0
        t_decode_s = 0.0
        t_fold_s = 0.0
        t_outer_s = 0.0
        for cls in sorted(st.u):
            if premerged is not None:
                if cls not in premerged:
                    continue
                merges[cls] = premerged[cls]
                pt = getattr(merges[cls], "phase_timings", None) or {}
                t_fetch_s += float(pt.get("fetch_s", 0.0))
                t_decode_s += float(pt.get("decode_s", 0.0))
                t_fold_s += float(pt.get("fold_s", 0.0))
                t_merge_s += float(pt.get("merge_total_s", 0.0))
            else:
                assert cohort is not None
                if not cohort.members(cls):
                    continue
                _tm0 = time.monotonic()
                _ug_kw = {"update_guards": self.update_guards} if self.update_guards is not None else {}
                merges[cls] = self.merge_fn(cohort, cls, cfg, view=views.get(cls), w_full=w_full, version=int(version), **_ug_kw)
                t_merge_s += max(0.0, time.monotonic() - _tm0)
                pt = getattr(merges[cls], "phase_timings", None) or {}
                t_fetch_s += float(pt.get("fetch_s", 0.0))
                t_decode_s += float(pt.get("decode_s", 0.0))
                t_fold_s += float(pt.get("fold_s", 0.0))
            ctrl = controls.get(cls) if controls else None
            _to0 = time.monotonic()
            if ctrl is None:
                steps[cls] = self.outer_fn(st.u[cls], merges[cls], cfg, ctl_new, version=int(version), cls=cls)
            else:
                steps[cls] = self.outer_fn(
                    st.u[cls], merges[cls], cfg, ctl_new, version=int(version), cls=cls, controls=ctrl,
                )
                logger.info(
                    "runtime_controls_override=outer_momentum fragment=%d version=%d cls=%s sequence=%d "
                    "mu=%s floor=%s cap_mult=%s force_apply=%d reset=%d %s",
                    int(st.fragment_id), int(version), cls, int(controls_sequence),
                    getattr(ctrl, "mu", None), getattr(ctrl, "floor", None), getattr(ctrl, "cap_mult", None),
                    1 if getattr(ctrl, "force_apply", False) else 0, 1 if getattr(ctrl, "reset", False) else 0,
                    _override_stats_text(getattr(steps[cls], "stats", None)),
                )
            t_outer_s += max(0.0, time.monotonic() - _to0)
        published_steps = steps
        scale = float(step_scale)
        if scale != 1.0:
            published_steps = {cls: _scaled_step(step, scale) for cls, step in steps.items()}
        _tp0 = time.monotonic()
        publication = self.publish_fn(
            st.pub, published_steps, cfg, views=views or None, version=int(version), bounds=bounds,
            rms_history=tuple(st.rms_window),
            **({'residual': st.publication_residual} if getattr(cfg, 'publication_residual', False) else {}),
            **({'exact_delta': _xd_mode} if (_xd_mode := (
                self.exact_publication if exact_publication is None else exact_publication)) in ("auto", "force", "direct", "direct_fb")
                or str(_xd_mode).startswith(("grid:", "add:")) else {}),
            **({'zstd_level': _z_level} if (_z_level := int(
                self.publication_zstd_level if zstd_level is None else zstd_level)) > 0 else {}),
            **({'zstd_library': self.publication_zstd_library} if _z_level > 0 and self.publication_zstd_library else {}),
        )
        cand = _Candidate(merges=merges, steps=steps, publication=publication, ctl_new=ctl_new)
        cand.delta, cand.halt = self.validate(
            st, publication, bounds=bounds, fixed_order=int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1)
        t_pub_s = max(0.0, time.monotonic() - _tp0)
        cand.phase_timings = {
            "fetch_s": t_fetch_s,
            "decode_s": t_decode_s,
            "fold_s": t_fold_s,
            "merge_total_s": t_merge_s,
            "outer_s": t_outer_s,
            "publish_s": t_pub_s,
        }
        if cand.halt is None:
            # direction-persistence telemetry of the PUBLISHED per-class update: never an input to the math,
            # behind an exception boundary (a failure = no stats, committed state kept)
            with st.lock:   # the fold happens in place under this lock (apply_candidate): never read it half-folded
                cand.persist_next, cand.persist_stats = _persistence.safe_step(
                    st.persist, published_steps, views or st.views, half_life_updates=self.persist_half_life,
                    fixed_order=int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1,
                    where=f"fragment {int(st.fragment_id)} version {int(version)}",
                )
            cand.persist_half_life = self.persist_half_life
            if cand.persist_stats:
                cand.persist_stats["persist_half_life"] = float(self.persist_half_life)   # pinned for replay
        # Absence pins the legacy gated rule in replay. Only the opt-in rule
        # needs an explicit pin, preserving default-path record bytes.
        if getattr(cfg, "outer_momentum_rule", "gated") == "force_apply_0.9_capped":
            cand.delta["outer_momentum_rule"] = 1.0
        # Sealed outer_arithmetic: pinned only when selected (absence = the library arithmetic in a replay).
        if int(getattr(cfg, "outer_arithmetic", 0) or 0) >= 1:
            cand.delta["outer_arithmetic"] = float(int(cfg.outer_arithmetic))
        cand.delta["w_full"] = w_full
        cand.delta["switch_guard_scale"] = scale
        if controls:
            record_control_pins(cand.delta, controls, controls_sequence, classes=tuple(steps))
        return cand

    def validate(self, st: FragmentSyncState, publication, bounds: Bounds | None = None, *,
                 fixed_order: bool = False) -> tuple[dict, str | None]:
        """Offline bounds on the applied delta (Pub' - Pub, fp32) and the
        cumulative window (trunk_chain's definition: the sum of the last
        `cumulative_window` per-version rms values). A publication whose
        own verdict is not an update (S1b validated the same bounds, or the
        encoder refused) is a halt with S1b's reason."""
        bounds = self.bounds if bounds is None else bounds
        stats: dict[str, float] = {}
        if not bool(getattr(publication, "is_update", True)):
            why = str(getattr(publication, "stats", {}).get("halt", "") or getattr(publication, "verdict", "noop"))
            return stats, f"publish:{why}"
        blob = getattr(publication, "blob", None)
        pub_new = getattr(publication, "pub_new", None)
        digest = getattr(publication, "digest", "")
        if not isinstance(blob, (bytes, bytearray)) or not blob or not isinstance(pub_new, torch.Tensor) or not digest:
            return stats, "bad_publication"
        if tuple(pub_new.shape) != tuple(st.pub.shape):
            return stats, "bad_publication"
        delta = pub_new.detach().float() - st.pub.detach().float()
        finite = bool(torch.isfinite(delta).all().item())
        if not finite:
            return {"agg_finite": 0.0}, "nonfinite"
        pub_stats = getattr(publication, "stats", None)
        flagged_zero = isinstance(pub_stats, Mapping) and bool(pub_stats.get(ZERO_UPDATE, False))
        if (flagged_zero or not bool(delta.any().item())) and getattr(publication, 'residual_new', None) is None and "router_avg.snapshots" not in (pub_stats or {}):
            return {"agg_finite": 1.0, "agg_rms": 0.0, "agg_max_abs": 0.0, ZERO_UPDATE: 1.0}, ZERO_UPDATE
        # Never trust a declared digest (review finding 13): recompute it from
        # the bytes, and re-derive Pub' through the box-side install contract.
        if pub_digest(pub_new, st.views) != str(digest):
            return stats, "digest_mismatch"
        install_fn = self.install_fn
        if install_fn is not None:
            try:
                reproduced = install_fn(st.pub, bytes(blob))
            except Exception as exc:
                logger.error("fragment %d: install of the candidate blob failed: %s", st.fragment_id, exc)
                return stats, "install_failed"
            if not torch.equal(reproduced.detach().reshape(-1), pub_new.detach().reshape(-1)):
                return stats, "install_mismatch"
        if fixed_order and delta.numel():
            # sealed outer_arithmetic = 1: the rms the bounds below judge, from a fixed-order double sum
            from mesh.runtime.trunk_syncer.merge import f64_dot as _f64_dot
            rms = math.sqrt(_f64_dot(delta, delta) / float(delta.numel()))
        else:
            rms = float(torch.sqrt(torch.mean(delta * delta)).item()) if delta.numel() else 0.0
        max_abs = float(delta.abs().max().item()) if delta.numel() else 0.0
        window = list(st.rms_window)
        keep = max(0, int(bounds.cumulative_window) - 1)
        cumulative = float(sum(window[-keep:]) if keep else 0.0) + rms
        stats.update({"agg_finite": 1.0, "agg_rms": rms, "agg_max_abs": max_abs, "cumulative_rms": cumulative})
        if rms > float(bounds.max_aggregate_rms):
            return stats, "aggregate_rms_bound"
        if max_abs > float(bounds.max_aggregate_abs):
            return stats, "aggregate_abs_bound"
        if cumulative > float(bounds.max_cumulative_rms):
            return stats, "cumulative_rms_bound"
        return stats, None


RC_PIN_PREFIX = "rc."


def _override_stats_text(stats: Any) -> str:
    """The outer step's `rc_*`/applied-momentum telemetry as key=value
    tokens for the per-application override log line."""
    if not isinstance(stats, Mapping):
        return ""
    keys = ("mu_eff", "gate", "M_norm", "F_norm", "momentum_scale", "cap_mom", "rc_cap_mult", "rc_floor_scale",
            "rc_forced_zero", "cancelled")
    return " ".join(f"{k}={stats[k]}" for k in keys if k in stats)


def record_control_pins(delta: dict, controls: Mapping[str, Any], sequence: int, *, classes: Sequence[str]) -> None:
    """Pin the applied override into the record stats (finite floats only;
    absent = not overridden) so `replay` re-applies the identical call."""
    written = False
    for cls in classes:
        ctrl = controls.get(cls)
        if ctrl is None:
            continue
        written = True
        mu = getattr(ctrl, "mu", None)
        floor = getattr(ctrl, "floor", None)
        cap_mult = getattr(ctrl, "cap_mult", None)
        if mu is not None:
            delta[f"{RC_PIN_PREFIX}{cls}.mu"] = float(mu)
        if floor is not None:
            delta[f"{RC_PIN_PREFIX}{cls}.floor"] = float(floor)
        if cap_mult is not None:
            delta[f"{RC_PIN_PREFIX}{cls}.cap_mult"] = float(cap_mult)
        delta[f"{RC_PIN_PREFIX}{cls}.force"] = 1.0 if getattr(ctrl, "force_apply", False) else 0.0
        delta[f"{RC_PIN_PREFIX}{cls}.reset"] = 1.0 if getattr(ctrl, "reset", False) else 0.0
        delta[f"{RC_PIN_PREFIX}{cls}.active"] = 1.0
    if written:
        delta[f"{RC_PIN_PREFIX}sequence"] = float(int(sequence))


def controls_from_record_stats(stats: Mapping[str, Any]) -> dict[str, Any] | None:
    """Inverse of `record_control_pins`: the per-class override a record was
    produced under (None when the record carries no pin)."""
    from mesh.runtime.runtime_controls import OuterMomentumControl

    out: dict[str, Any] = {}
    for key, value in stats.items():
        if not key.startswith(RC_PIN_PREFIX) or not key.endswith(".active"):
            continue
        cls = key[len(RC_PIN_PREFIX):-len(".active")]
        if not cls or float(value) != 1.0:
            continue
        mu = stats.get(f"{RC_PIN_PREFIX}{cls}.mu")
        floor = stats.get(f"{RC_PIN_PREFIX}{cls}.floor")
        cap_mult = stats.get(f"{RC_PIN_PREFIX}{cls}.cap_mult")
        out[cls] = OuterMomentumControl(
            mu=None if mu is None else float(mu), floor=None if floor is None else float(floor),
            cap_mult=None if cap_mult is None else float(cap_mult),
            force_apply=float(stats.get(f"{RC_PIN_PREFIX}{cls}.force", 0.0)) == 1.0,
            reset=float(stats.get(f"{RC_PIN_PREFIX}{cls}.reset", 0.0)) == 1.0,
        )
    return out or None


def _scaled_step(step: Any, scale: float) -> Any:
    """A copy of an S1b StepResult with the EXPOSED update scaled (D_exact,
    M); the committed velocity u_new is left as computed (one-version
    transient of the switch guard, documented)."""
    changes = {}
    for name in ("D_exact", "D", "M"):
        t = getattr(step, name, None)
        if isinstance(t, torch.Tensor):
            changes[name] = t * float(scale)
    if is_dataclass(step):
        from dataclasses import replace as dc_replace
        return dc_replace(step, **changes)
    out = copy.copy(step)
    for k, v in changes.items():
        setattr(out, k, v)
    return out


def apply_candidate(st: FragmentSyncState, record: VersionRecord, cand: _Candidate | None) -> None:
    """The state swap of section 4.3 step (3); the caller holds st.lock."""
    if 'p1.hard_s' in record.stats:
        st.meta = dict(st.meta or {}, p1_hard_s=float(record.stats['p1.hard_s']),
                       p1_hard_version=int(record.version))
    policy = DensityPolicy.from_stats(record.stats, version=record.version)
    if policy is not None:
        control = DensityControl(policy, (st.meta or {}).get('density_control'))
        control.committed(policy)
        st.meta = dict(st.meta or {}, density_control=control.to_dict())
    participation = {}
    for key, value in record.stats.items():
        if key.startswith('deadline_state.'):
            _, node, field_name = key.split('.')
            participation.setdefault(node, {})[field_name] = bool(value) if field_name == 'eligible' else int(value)
    if participation:
        st.meta = dict(st.meta or {}, deadline_participation=participation)
    nominal = {}
    for key, value in record.stats.items():
        if key.startswith('nominal_capacity.'):
            _, node, field_name = key.split('.')
            nominal.setdefault(node, {})[field_name] = int(value)
    if nominal:
        st.meta = dict(st.meta or {}, nominal_declarations=nominal)
    generations = dict((st.meta or {}).get('fragment_generations', {}))
    for row in record.contributors:
        key = f'{row.node_id}:{row.incarnation}'
        generations[key] = max(int(generations.get(key, 0)), row.fragment_generation)
    if generations:
        st.meta = dict(st.meta or {}, fragment_generations=generations)
    if "router_avg" in st.u:
        # The lag rule judges a (version-1) snapshot against the digest that was
        # current at that version -- after a NOOP too, where the digest stayed.
        st.meta = dict(st.meta or {}, router_previous_digest=st.digest)
    st.version = int(record.version)
    st.digest = str(record.digest)
    if record.kind == KIND_UPDATE:
        assert cand is not None and cand.halt is None
        st.pub = cand.publication.pub_new
        st.publication_residual = getattr(cand.publication, 'residual_new', None)
        for cls, step in cand.steps.items():
            st.u[cls] = step.u_new
        if cand.persist_next:
            _persistence.safe_commit(st.persist, cand.persist_next, half_life_updates=cand.persist_half_life)
        st.ctl = cand.ctl_new
        st.rms_window.append(float(cand.delta.get("agg_rms", 0.0)))
        st.halts = 0
        if st.ctl is not None and hasattr(st.ctl, "w_full") and "w_full" in record.stats:
            st.ctl.w_full = float(record.stats["w_full"])
    elif record.reason == REASON_HALT:
        st.halts += 1
        if _halt_resume.is_stop_record(record):
            # sealed halt_resume_pubkey: the record that tripped the breaker says so, and whoever applies
            # it (the home that wrote it, a restart, a takeover from any checkpoint) holds the fragment stopped
            st.stopped = True
            st.meta = dict(st.meta or {}, halt_stop_version=int(record.version))
            _op_seq = _operator_pause.record_seq(record)
            if _op_seq is not None:               # sealed operator_pause: the stop is the operator's pause
                st.meta[_operator_pause.META_SEQ] = max(int(st.meta.get(_operator_pause.META_SEQ, 0)), int(_op_seq))
                st.meta[_operator_pause.META_VERSION] = int(record.version)
    elif _halt_resume.is_resume_record(record):
        # the operator's resume of the halt just before it. The home that commits it has verified the
        # statement; a home that replays it verifies the record before it opens a round (settle_replayed_resumes)
        st.stopped = False
        st.halts = 0
        st.meta = {k: v for k, v in dict(st.meta or {}).items() if k != "halt_stop_version"}
        pending = getattr(st, "_replayed_halt_resumes", None)
        if pending is None:
            pending = st._replayed_halt_resumes = []
        pending.append(record)


# --------------------------------------------------------------------------
# default packet statistics (CSRC lanes)
# --------------------------------------------------------------------------

def csrc_lane_stats(cls: str, fresh: bytes, debt: bytes, view: Any = None, *, fixed_order: bool = False) -> dict:
    """Lane statistics from CSRC bytes via the canonical decoder and
    `trunk_chain.contribution_stats` (rms over the fragment's numel of the
    dequantized FRESH delta; max_abs and finiteness over fresh and debt).
    Undecodable bytes are reported non-finite (refused `nonfinite`)."""
    from mesh.runtime.backbone.csrda_wire import CsrdaWireError, decode_contribution
    from mesh.runtime.backbone.trunk_chain import contribution_stats

    try:
        s = contribution_stats(decode_contribution(fresh), fixed_order=fixed_order)
        out = {
            "finite": bool(s["finite"]), "rms": float(s["rms"]), "max_abs": float(s["max_abs"]),
            "numel": int(s.get("numel", 0)),
        }
        out["norm"] = out["rms"] * math.sqrt(out["numel"]) if out["numel"] else 0.0
        if debt:
            d = contribution_stats(decode_contribution(debt), fixed_order=fixed_order)
            out["max_abs"] = max(out["max_abs"], float(d["max_abs"]))
            out["finite"] = out["finite"] and bool(d["finite"])
        return out
    except (CsrdaWireError, ValueError, KeyError, TypeError):
        return {"finite": False, "rms": float("nan"), "max_abs": float("nan"), "norm": 0.0, "numel": 0}


def csrc_packet_identity(env: Envelope, lane: LanePacket, fresh: bytes, debt: bytes, view: Any = None) -> str | None:
    """Bind a CSRC packet to its envelope (review finding 17): the frame
    header must name this fragment, this node, the boundary this version
    produces (boundary_index == version + 1) and, when the class view is
    known, its geometry (keys/numels/lane/block/bits). Returns the refusal
    reason or None."""
    from mesh.runtime.backbone.csrda_wire import CsrdaWireError, peek_contribution

    expect_geom = None
    if view is not None and hasattr(view, "geometry_hash"):
        try:
            expect_geom = int(view.geometry_hash())
        except Exception:  # a view without a computable geometry: skip that check
            expect_geom = None
    for blob in (fresh, debt):
        if not blob:
            continue
        try:
            head = peek_contribution(blob)
        except CsrdaWireError:
            return REASON_MALFORMED
        if int(head["fragment_id"]) != int(env.fragment_id) or int(head["box_id"]) != int(env.node_id):
            return REASON_IDENTITY_MISMATCH
        if int(head["boundary_index"]) != int(env.version) + 1:
            return REASON_IDENTITY_MISMATCH
        if "applied_seq" in head and int(head["applied_seq"]) != int(env.version):
            return REASON_IDENTITY_MISMATCH          # the relay's rule too: applied_seq = the version offered against
        if expect_geom is not None and int(head["geometry_hash"]) != expect_geom:
            return REASON_IDENTITY_MISMATCH
        if view is not None:
            bs = getattr(view, "block_size", None)
            vb = getattr(view, "value_bits", None)
            if (bs is not None and int(head["block_size"]) != int(bs)) or (vb is not None and int(head["value_bits"]) != int(vb)):
                return REASON_IDENTITY_MISMATCH
    return None


_PASS = {"finite": True, "rms": 0.0, "max_abs": 0.0}


# --------------------------------------------------------------------------
# the syncer
# --------------------------------------------------------------------------

def _ingest_max_pages() -> int:
    raw = os.environ.get("MESH_SCALE_TRUNK_PAGED_INGEST", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return 1
    try:
        return max(1, min(64, int(os.environ.get("MESH_SCALE_TRUNK_MAX_PAGES", "16"))))
    except ValueError:
        return 16


def _compact_record_stats_enabled(roster_size: int) -> bool:
    raw = os.environ.get("MESH_SCALE_TRUNK_COMPACT_STATS", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    return int(roster_size) > 32


class TrunkSyncer:
    """Module docstring. `states` are the home fragments' `FragmentSyncState`s
    (genesis or restored); `views[p][cls]` are S1b's FragmentClassViews;
    `stats_fn(cls, fresh, debt, view)` computes admission lane statistics
    (default: CSRC decode). Drive it with `start()` then `tick()`."""

    def __init__(
        self,
        *,
        transport: SyncerTransport,
        states: Mapping[int, FragmentSyncState],
        roster: Mapping[int, Member],
        throughput: Mapping[int, ThroughputClass],
        bounds: Bounds,
        run_epoch: int,
        loop_cfg: SyncerLoopConfig | None = None,
        cfg: Any = None,
        views: Mapping[int, Mapping[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        merge_fn: Callable | None = None,
        outer_fn: Callable | None = None,
        publish_fn: Callable | None = None,
        stats_fn: Callable[..., Mapping[str, float]] | None = None,
        ctl_codec: Any = None,
        code_version: str | None = None,
        roster_epoch: int = 0,
        since_seq: int | Mapping[int, int] = 0,
        required_classes: Mapping[int, Sequence[str]] | None = None,
        holder: str = "",
        identity_fn: Callable[..., str | None] | None = None,
        install_fn: Callable | None = None,
        state_dir: str | None = None,
        live_seed_exclude: Iterable[int] = (),
        runtime_controls_file: str | None = None,
        roster_tracker: Any = None,
        allow_empty_fragments: bool = False,
        update_guards: Any = None,
        ledger_run_fragments: Sequence[int] | None = None,
    ) -> None:
        self.update_guards = update_guards
        # every fragment id of the run (sealed recorded guard ledger: `_predecessor_ledger_records`)
        self.ledger_run_fragments = tuple(int(g) for g in (ledger_run_fragments or ()))
        # Roster members NOT expected from the start (spare join slots): never
        # seeded live, so they raise no silent / late alarms until they send.
        self._live_seed_exclude: frozenset[int] = frozenset(int(n) for n in live_seed_exclude)
        self.roster_tracker = roster_tracker
        self._allow_empty_fragments = bool(allow_empty_fragments)
        if not states and not allow_empty_fragments:
            raise SyncerError("a syncer needs at least one home fragment")
        self.transport = transport
        self._launch_gate = None
        self._launch_held_at = None
        if os.environ.get('MESH_START_LINE_DIR'):
            from mesh.runtime.start_line import LaunchGate
            self._launch_gate = LaunchGate(os.environ['MESH_START_LINE_DIR'])
        self.loop_cfg = loop_cfg or SyncerLoopConfig()
        self.cfg = cfg if cfg is not None else syncer_config_from_env()
        from mesh.runtime.lambda_seal import lambda_seal_active
        lambda_seal_active()
        if hasattr(self.cfg, "validate"):
            self.cfg.validate()
        self.bounds = bounds
        self.run_epoch = int(run_epoch)
        self.holder = str(holder or default_holder(sorted(int(p) for p in states)))
        # Local state directory (MESH_TRUNK_SYNCER_STATE_DIR): the last lease
        # (holder, term, token, expiry) and the checkpoint pointer, so a restart
        # re-presents its lease before it replays and resumes.
        self.state_dir = state_dir if state_dir is not None else (os.environ.get("MESH_TRUNK_SYNCER_STATE_DIR", "").strip() or None)
        if self.state_dir:
            os.makedirs(self.state_dir, exist_ok=True)
        self.identity_fn = identity_fn or csrc_packet_identity
        # K: the loop knob, never below the offline bound (review finding 19);
        # K: the loop knob, never below the offline bound (review finding 19);
        # allow 0 ONLY under auto_learners when explicitly configured for
        # ownerless simulator fleets (never under dynamic_roster or defaults).
        _allow_ownerless_dyn = (
            self.loop_cfg.dynamic_roster
            and (
                self.loop_cfg.allow_ownerless_dynamic_roster
                or os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_DYNAMIC_ROSTER", "0").strip().lower()
                in ("1", "true", "yes", "on")
            )
        )
        self._last_merged_version: dict[int, dict[int, int]] = {int(p): {} for p in states}
        # coverage_spread (TRUNK_COVERAGE.md).
        # (fragment, version) -> (strata, rotation start, salt) of the round that opens there, as stamped
        self._cov_plan: dict[tuple[int, int], tuple[int, int, str]] = {}
        # fragment -> the rotation in progress: start, strata, when this home opened it, and the
        # learners whose scheduled offer reached it in time ("arrivals") or after its round closed ("late")
        self._cov_rot: dict[int, dict[str, Any]] = {}
        # fragment -> (version, strata, salt, rotation opened at) of the round that closed last
        self._cov_prev: dict[int, tuple[int, int, str, float, int]] = {}
        # node -> when this home first held it in its roster (a rotation schedules only earlier members)
        self._cov_added_at: dict[int, float] = {}
        # state shared by fragments that close side by side (parallel_fragment_close)
        self._shared_state_lock = threading.RLock()
        self._syncer_metrics_lock = threading.RLock()
        _allow_ownerless = (
            (
                int(self.loop_cfg.quorum_owners) == 0
                and self.loop_cfg.auto_learners
                and not self.loop_cfg.dynamic_roster
                and os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            or _allow_ownerless_dyn
        )
        _min_q = 0 if _allow_ownerless else int(getattr(bounds, "min_quorum_owners", 1))
        self.quorum_owners = 0 if _allow_ownerless_dyn else max(int(self.loop_cfg.quorum_owners), _min_q)
        self.roster: dict[int, Member] = {}
        for node, member in dict(roster).items():
            self.roster[int(node)] = member if isinstance(member, Member) else Member(**dict(member))
        self.throughput = {int(k): v for k, v in dict(throughput).items()}
        self.views = {int(k): dict(v) for k, v in dict(views or {}).items()}
        # Classes every envelope must carry per fragment: the fragment's views
        # (both when it has both), or an explicit override.
        if required_classes is not None:
            self._required = {int(k): tuple(sorted(str(c) for c in v)) for k, v in dict(required_classes).items()}
        else:
            self._required = {p: tuple(sorted(v)) for p, v in self.views.items()}
        if any("router_avg" in classes for classes in self._required.values()):
            from mesh.runtime.trunk_syncer.router_avg import enabled
            if not enabled() or self.loop_cfg.H != 24:
                raise ValueError("router_avg home requires MESH_TRUNK_ROUTER_FAMILY=1 and H=24")
            if any("router_avg" in c and c != ("router_avg",) for c in self._required.values()):
                raise ValueError("router_avg must occupy a dedicated fragment")
            from mesh.runtime.trunk_syncer.router_avg import wire_dtype
            for p, family_views in self.views.items():
                if "router_avg" in family_views and states[p].pub.dtype != wire_dtype(tuple(family_views["router_avg"].keys)):
                    raise ValueError("router_avg canonical dtype must match family keys (QB requires fp32)")
        self.roster_epoch = int(roster_epoch)
        self._clock = clock
        self._wall_clock = wall_clock
        self.stats_fn = stats_fn or csrc_lane_stats
        self.ctl_codec = ctl_codec or DefaultControllerCodec()
        self.code_version = str(code_version or default_code_version())
        self.engine = SyncerEngine(
            cfg=self.cfg, bounds=bounds, merge_fn=merge_fn, outer_fn=outer_fn, publish_fn=publish_fn,
            install_fn=install_fn, update_guards=self.update_guards,
        )
        if bool(getattr(self.loop_cfg, "exact_publication", False)):
            self.engine.exact_publication = "auto"
        if bool(getattr(self.loop_cfg, "router_delta", False)):
            self.engine.router_delta = "auto"
        if bool(getattr(self.loop_cfg, "publication_direct", False)) and bool(getattr(self.loop_cfg, "exact_publication", False)):
            self.engine.exact_publication = "direct"
        if int(getattr(self.loop_cfg, "publication_zstd_level", 0) or 0) > 0:
            self.engine.publication_zstd_level = int(self.loop_cfg.publication_zstd_level)
        if bool(getattr(self.loop_cfg, "skip_stale_pull", False)) and hasattr(self.transport, "live_pull"):
            self.transport.live_pull = True
        # Sealed dist_mirrors (dist.py): set by the home process; a blob is pushed to the mirrors before
        # its record is built and the record says which hold it. None: nothing is pushed, as before.
        self.dist_pusher = None
        # Manual runtime controls (mesh/runtime/runtime_controls.py): the
        # operator's outer_momentum diagnostic override, polled from
        # MESH_RUNTIME_CONTROLS_FILE / <state_dir>/runtime_controls.json on
        # every tick (rate-limited); None = inert, the outer step is the
        # validated call bit for bit.
        from mesh.runtime.runtime_controls import (
            DEFAULT_FILENAME as _RC_DEFAULT_FILENAME,
            ENV_FILE as _RC_ENV_FILE,
            RuntimeControls as _RuntimeControls,
        )
        rc_path = runtime_controls_file
        if rc_path is None:
            rc_path = os.environ.get(_RC_ENV_FILE, "").strip() or (
                os.path.join(self.state_dir, _RC_DEFAULT_FILENAME) if self.state_dir else None
            )
        self._runtime_controls = (
            _RuntimeControls(rc_path, log=lambda line: logger.warning("syncer %s %s", self.holder, line),
                             poll_every=1, step_aware=False, active_filter=self._filter_outer_controls)
            if rc_path else None
        )
        self._rc_last_poll_at: float | None = None
        self._rc_refused: set[tuple[int, str]] = set()
        self._rc_reset_applied: dict[tuple[int, str], int] = {}   # (fragment, cls) -> sequence whose reset committed
        self._rc_reset_seeded = False
        self._rc_density_ack = None
        self._rc_density_retry_key = None
        self._rc_density_retry_at = 0.0
        self._rc_density_retry_delay = 1.0
        self._rc_density_applied: tuple | None = None    # (sequence, rda, avg) staged from the controls file
        self.env_digest = blake(canonical_json({
            "loop": self.loop_cfg.to_dict(), "cfg": _config_dict(self.cfg), "bounds": bounds.to_dict(),
            "reduction": REDUCTION,
        }))
        self.fragments: tuple[int, ...] = tuple(sorted(int(p) for p in states))
        self._states: dict[int, FragmentSyncState] = {}
        window = max(1, int(bounds.cumulative_window))
        for p in self.fragments:
            st = states[p]
            if int(st.fragment_id) != p:
                raise SyncerError(f"state for fragment {st.fragment_id} keyed as {p}")
            if st.rms_window.maxlen != window:
                st.rms_window = deque(list(st.rms_window)[-window:], maxlen=window)
            if st.views is None and p in self.views:
                st.views = self.views[p]
            self._states[p] = st
        if self.update_guards is not None:
            if self.state_dir:
                self.update_guards.attach_state_dir(self.state_dir)
            for p in self.fragments:
                ug_meta = (self._states[p].meta or {}).get("update_guards_state")
                if isinstance(ug_meta, Mapping):
                    self.update_guards.import_state(ug_meta, merge=True)
                # a state rebuilt at start by replaying records on a checkpoint: the guards follow the records
                for _rec in getattr(self._states[p], "_replayed_records", ()) or ():
                    self.update_guards.observe_replayed_record(p, _rec)
                _led = getattr(self._states[p], "_ledger_records", None)
                if _led is None and getattr(self.update_guards, "recorded", None) is not None:
                    # sealed recorded ledger, a home that starts on a fragment it replayed: what the
                    # fragment's last record had read of OTHER fragments is read from the relays, as at an
                    # adoption (a home that starts again holds what it held; ReplayError if it cannot)
                    _led = _predecessor_ledger_records(self, p, self._states[p], getattr(self.transport, "poll_records", None))
                for _g, _rec in _led or ():
                    self.update_guards.observe_ledger_record(_g, _rec)
                if getattr(self._states[p], "_ledger_whole", False):
                    self.update_guards.recorded.own_history_read = True
                    self.update_guards.recorded.whole_read_cache = None
            logger.info(
                "syncer %s update_guards=ENABLED aggregation_mode=%s state_digest=%s",
                self.holder,
                self.update_guards.policy.aggregation_mode,
                self.update_guards.state_digest()[:12],
            )
        self.w_full = 0.0
        lc = self.loop_cfg
        self._clocks: dict[int, RoundClock] = {
            p: RoundClock(
                H=lc.H, tau=lc.tau, quorum_owners=self.quorum_owners, min_cohort=lc.min_cohort,
                grace_gamma=lc.grace_gamma, close_budget=lc.close_budget_value, close_margin_s=lc.close_margin_s,
                anchored_due=lc.anchored_due, slow_cap=lc.slow_cap,
                step_s_init=self._clock_step_s_seed(), ema_alpha=lc.clock_ema_alpha,
                live_horizon_periods=lc.live_horizon_periods, clock=clock,
            )
            for p in self.fragments
        }
        self._rounds: dict[int, _Round | None] = {p: None for p in self.fragments}
        # Ephemeral scheduling privileges, separate from membership/admission.
        # Restart in probation; old liveness must not resurrect an island.
        from mesh.runtime.trunk_syncer.participation import Participation
        self._participation: dict = {
            (p, int(node)): Participation(**state)
            for p, st in self._states.items()
            for node, state in (st.meta or {}).get('deadline_participation', {}).items()
            if int(node) in self.roster
        }
        self._timely_offers: dict[int, set[str]] = {p: set() for p in self.fragments}
        self._records: dict[int, list[VersionRecord]] = {p: [] for p in self.fragments}
        self._checkpoints: dict[int, list[Checkpoint]] = {p: [] for p in self.fragments}
        seen_cap = int(self.loop_cfg.max_seen_offers)
        if seen_cap == 0 and self._fold_at_intake_active():
            seen_cap = 262_144
        self._seen = SeenLedger(max_offers=seen_cap)
        self._generations = {p: dict((st.meta or {}).get('fragment_generations', {}))
                             for p, st in self._states.items()}
        self._nominal_declarations = {}
        from dataclasses import replace
        for state in self._states.values():
            for node, row in (state.meta or {}).get('nominal_declarations', {}).items():
                node = int(node)
                sequence = (int(row['incarnation']), int(row['sequence']))
                if node in self.throughput and sequence > self._nominal_declarations.get(node, (-1, -1)):
                    self.throughput[node] = replace(self.throughput[node], nominal_tokens_per_step=int(row['tokens']))
                    self._nominal_declarations[node] = sequence
        # Ingest cursor PER FRAGMENT (review finding 9): home sequences are
        # global, so one shared cursor could skip a fragment's envelope.
        if isinstance(since_seq, Mapping):
            self._frag_seq: dict[int, int] = {p: int(since_seq.get(p, 0)) for p in self.fragments}
        else:
            self._frag_seq = {p: int(since_seq) for p in self.fragments}
        self._pacing_reports = {}
        self._pacing_target = None
        self._pacing_target_at = None
        self._live: dict[int, tuple[float, float]] = {}   # node -> (reported step_s, last heard), any home fragment
        # WP F (PHASE_TRANSITION.md 2.6): node -> clock time until which it
        # is EXCUSED (transitioning): not silent, not live (holds no early
        # close), not late. Ended by its next envelope or the deadline.
        self._transition_until: dict[int, float] = {}
        self._inflight: dict[int, tuple] = {}             # p -> (record, blob, cand, halt_detail) awaiting a durable outcome
        self.lease: Lease | None = None
        self.lease_lost = False
        self.term: int | None = None
        self.metrics: dict[str, float] = {}
        self.close_phase_history: deque = deque(maxlen=512)
        self.last_close_phases: dict[int, dict[str, float]] = {}
        self._commit_started: dict[int, tuple[int, float]] = {}
        self._cycle_finished: dict[int, float] = {}
        self.alarms: list[str] = []                        # operator alarms (section 12): circuit_breaker, late_alarm, lease_lost, ...
        self._late_streak: dict[tuple[int, int], int] = {}  # (node, fragment) -> consecutive versions absent while live
        self._last_close_at: float | None = None            # close-gap stagger (loop_cfg.close_gap_factor)
        self._gap_cursor: int = 0                            # round-robin start for the gap scan (no starvation)
        self._anchored: set[tuple[int, int]] = set()        # (fragment, version) anchor checkpoints written
        self._lease_held_once = False
        self._lease_failures = 0                            # protocol/state re-claim failures (terminal at the cap)
        self._lease_terminal = False
        self._lease_retry_at = 0.0
        self._lease_transient_streak = 0
        self._lease_outage_since: float | None = None
        self._heard: set[int] = set()                        # distinct roster members heard on this home in this run
        self._silent: set[int] = set()                       # roster members currently past the silence horizon
        self._noop_streak: dict[int, int] = {}               # fragment -> consecutive quorum/cohort NOOPs
        self._quorum_held: dict[int, tuple[int, float]] = {}  # fragment -> (version, hold start) of a round kept open for its owner quorum
        self._pending_ckpts: dict[tuple[int, int], float] = {}   # (fragment, version) -> replication deadline
        self._lease_change: str | None = None                 # set by the transport's on_lease_change callback
        self._claiming = False                                # a lease call of our own is in progress
        self._started_at = 0.0
        self._started = False
        self._stopped = False
        # Sealed legacy_trunk_home.halt_resume_pubkey (halt_resume.py): set by the home from its verified run
        # object before start(); None = the run does not seal it and nothing of it is used.
        self.halt_resume: _halt_resume.HaltResumeAuthority | None = None
        # Sealed legacy_trunk_home.operator_pause (operator_pause.py): the authority, the verified pause
        # statement in force (None = none) and the highest resume seq this process has seen.
        self.operator_pause: _operator_pause.OperatorPauseAuthority | None = None
        self._operator_pause_armed: _operator_pause.Statement | None = None
        self._operator_pause_resumed_seq = 0
        self._hook_transport_lease_change()
        # Runtime configuration epochs (operator arm flips): the ACTIVE config
        # per fragment, switched atomically at the fragment's next boundary.
        self.config_epoch = 0
        self._config_changes: dict[str, Any] = {}          # accumulated persisted changes (run-epoch scoped)
        self._config_history: list[dict] = []               # [{epoch, changes (plain), applied: {p: version}}]
        self._staged: tuple[int, dict] | None = None        # (epoch, changes) waiting for each fragment's boundary
        self._frag_cfg: dict[int, Any] = {p: self.cfg for p in self.fragments}
        self._frag_bounds: dict[int, Bounds] = {p: bounds for p in self.fragments}
        self._frag_quorum: dict[int, int] = {p: self.quorum_owners for p in self.fragments}
        self._frag_min_cohort: dict[int, int] = {p: int(self.loop_cfg.min_cohort) for p in self.fragments}
        # Configured thresholds remain separate from the per-open latch.
        self._round_min_cohort: dict[int, int] = {}
        self._round_cohort_eligible: dict[int, int] = {}
        self._cohort_first_heard: dict[tuple[int, int], float] = {}
        self._cohort_bumped: set[tuple[int, int]] = set()
        self._cohort_silent_returned: set[tuple[int, int]] = set()
        self._frag_learner_weight: dict[int, float] = {p: float(self.loop_cfg.learner_weight) for p in self.fragments}
        self._frag_w_full: dict[int, float] = {p: 0.0 for p in self.fragments}
        self._round_w_full: dict[int, float] = {}
        self._frag_epoch: dict[int, int] = {p: 0 for p in self.fragments}
        self._frag_env_digest: dict[int, str] = {p: self.env_digest for p in self.fragments}
        self._frag_changed: dict[int, tuple[str, ...]] = {p: () for p in self.fragments}   # keys switched at the last boundary
        self._switch_guard: dict[int, float | None] = {p: None for p in self.fragments}    # applied rms of the last pre-switch UPDATE
        self._retry_count: dict[int, int] = {p: 0 for p in self.fragments}
        self._failover_prior_term_version: dict[int, int] = {}                             # p -> version accepting pre-failover terms
        self._pending_removals: set[int] = set()                                            # fragments waiting for round boundary to detach
        self._newly_adopted: set[int] = set()                                               # fragments adopted via failover/move awaiting first commit
        self._handoff_cutover: set[int] = set()                                             # departing fragments whose relay already cut over (not_home)
        self._density: dict[int, DensityControl] = {}
        if self.loop_cfg.density_policy:
            initial = DensityPolicy(0, 0, self.cfg.density_at_step(0), self.cfg.sensitive_density_at_step(0))
            saved = {}
            if self.state_dir:
                path = os.path.join(self.state_dir, 'density.json')
                if os.path.exists(path):
                    with open(path) as handle:
                        doc = json.load(handle)
                    if int(doc['run_epoch']) != self.run_epoch:
                        raise SyncerError('density policy belongs to a different run epoch')
                    saved = doc['fragments']
                    # the runtime-controls acknowledgement rides in the same file: a restored
                    # override is recognisable as such (review N3)
                    self._rc_density_ack = doc.get('runtime_controls')
            for p, state in self._states.items():
                control = DensityControl(initial, (state.meta or {}).get('density_control'))
                local = saved.get(str(p))
                if local:
                    newer = DensityControl(initial, local)
                    if newer.active.effective_version <= state.version and newer.active.epoch >= control.active.epoch:
                        control.committed(newer.active)
                    if newer.pending and newer.pending.epoch > control.active.epoch:
                        control.pending = newer.pending
                self._density[p] = control
        self._restore_config()
        self._refresh_w_full()

    # -- lifecycle ---------------------------------------------------------

    def start(self, now: float | None = None) -> int | None:
        """Register the version-0 digests, acquire the term lease, write the
        anchor checkpoints (a version that is `0 mod A`), then open a round
        on every live fragment. A lease refused `held` (a live lease of a
        predecessor without its token: the relay makes a restarted holder
        wait for expiry) is transient: the syncer starts in the lease-lost
        state, refuses every offer `lease_lost`, and `tick()` keeps claiming
        until the lease lapses; returns None in that case, else the term."""
        if self._started:
            raise SyncerError("already started")
        now = self._now(now)
        if self.loop_cfg.density_policy and self._runtime_controls is not None:
            self._runtime_controls.safe_poll(None)
            self._apply_density_control()  # reconcile before opening rounds
        # The version-0 head digests go to the relay BEFORE the lease claim so
        # learners can verify version 0 (S3: register_genesis / lease(genesis=)).
        genesis = {p: str(st.digest) for p, st in self._states.items() if int(st.version) == 0}
        register = getattr(self.transport, "register_genesis", None)
        if genesis and register is not None:
            register(genesis)
        # Dynamic standby / replacement home starting with 0 assigned fragments:
        # skip lease claim until a signed home_map assigns fragments via add_fragment().
        if not self.fragments:
            self.lease_lost = True
            self._started = True
            self._started_at = now
            self._seed_live(now)
            return None
        # A restart re-presents its persisted lease first (renew while it is
        # unexpired); otherwise it claims under the same stable holder id.
        if self._represent_lease(now, genesis=genesis or None) is None:
            try:
                self._acquire_lease(now, genesis=genesis or None)
            except Exception as exc:
                if _lease_refusal(exc) != "held":
                    raise
                self.lease_lost = True
                self._started = True
                self._started_at = now
                self._count("trunk_lease_held")
                self._alarm(f"lease_held@start:{self.holder}")
                return None
        for p in self.fragments:
            if not self._ensure_anchor(self._states[p]):
                raise SyncerError(f"fragment {p}: anchor checkpoint at version {self._states[p].version} was not accepted")
        self._started = True
        self._started_at = now
        self._seed_live(now)
        for p in self.fragments:
            st = self._states[p]
            self._settle_replayed_resumes(p)
            if not st.stopped and not st.sealed:
                self._open_round(p, now)
        return int(self.term)

    # -- a halted fragment and the operator's resume (halt_resume.py) ----------

    def attach_halt_resume(self, authority: "_halt_resume.HaltResumeAuthority | None") -> None:
        """The home's verified run object seals halt_resume_pubkey: from here on the halt that trips the
        breaker is written into the record, and `resume_halted` takes the operator's statement."""
        self.halt_resume = authority
        if self._started:
            for p in self.fragments:
                self._settle_replayed_resumes(p)

    def _settle_replayed_resumes(self, p: int) -> None:
        """Before a round opens on a state this home did not build itself: every resume record the replay
        applied must carry the sealed operator's signature. One that does not (or any, on a home whose run
        seals no operator key) leaves the fragment stopped, with an alarm: the chain says an operator
        resumed it and nothing shows that one did. A stopped fragment of such a run gets its parking round,
        so later offers are refused as the home that tripped refused them."""
        st = self._states.get(int(p))
        if st is None:
            return
        pending = list(getattr(st, "_replayed_halt_resumes", None) or ())
        if pending:
            st._replayed_halt_resumes = []
            for rec in pending:
                if self.halt_resume is None or not self.halt_resume.verify_record(rec):
                    st.stopped = True
                    self._count("trunk_halt_resume_unverified")
                    self._alarm(f"halt_resume_unverified:f{int(p)}@v{int(rec.version)}")
                    logger.error("fragment %d: the resume record at version %d is not signed by the sealed operator key%s; "
                                 "the fragment stays stopped", int(p), int(rec.version),
                                 "" if self.halt_resume is not None else " (this run seals none)")
        if (st.stopped and not st.sealed and self._started and self._rounds.get(int(p)) is None
                and "halt_stop_version" in (st.meta or {})):
            self._rounds[int(p)] = _Round(version=int(st.version), fragment_id=int(p))

    # -- the operator's pause of the whole run (operator_pause.py) --------------

    def attach_operator_pause(self, authority: "_operator_pause.OperatorPauseAuthority | None") -> None:
        """The home's verified run object seals operator_pause: from here on `arm_operator_pause` takes
        the operator's statements."""
        self.operator_pause = authority

    def _refuse_operator_pause(self, reason: str, detail: str) -> "_operator_pause.OperatorPauseError":
        self._count("trunk_operator_pause_refused")
        self._count(f"trunk_operator_pause_refused:{reason}")
        self._alarm(f"operator_pause_refused:{reason}")
        logger.warning("operator pause statement REFUSED (%s): %s; nothing changes", reason, detail)
        return _operator_pause.OperatorPauseError(reason, detail)

    def arm_operator_pause(self, statement: Any) -> str:
        """Take the operator's signed statement for the whole run. A PAUSE is armed: every fragment whose
        chain has not recorded a pause of that seq (or a later one) opens no further round and gets its
        pause record (`commit_operator_pause`). A RESUME of the armed seq (or a later one) disarms it;
        the fragments already paused are reopened one by one by the operator's resume statements for
        their pause records (`resume_halted`). Returns "armed", "disarmed" or "unchanged". A statement
        that does not verify is refused (OperatorPauseError), counted
        (trunk_operator_pause_refused:<reason>), logged, and changes nothing."""
        if self.operator_pause is None:
            raise self._refuse_operator_pause(_operator_pause.REFUSED_NOT_SEALED, "this run does not seal operator_pause")
        try:
            got = self.operator_pause.check_statement(statement)
        except _operator_pause.OperatorPauseError as exc:
            raise self._refuse_operator_pause(exc.reason, str(exc)) from None
        armed = self._operator_pause_armed
        if got.action == _operator_pause.ACTION_RESUME:
            self._operator_pause_resumed_seq = max(int(self._operator_pause_resumed_seq), int(got.seq))
            if armed is not None and int(armed.seq) <= int(got.seq):
                self._operator_pause_armed = None
                self._count("trunk_operator_pause_disarmed")
                self._alarm(f"operator_pause_disarmed:seq{int(got.seq)}")
                logger.warning("OPERATOR RESUME seq %d: no further fragment is paused; a paused fragment opens again "
                               "with the operator's resume statement for its pause record", int(got.seq))
                return "disarmed"
            return "unchanged"
        if int(got.seq) <= int(self._operator_pause_resumed_seq) or (armed is not None and int(got.seq) <= int(armed.seq)):
            return "unchanged"
        self._operator_pause_armed = got
        self._count("trunk_operator_pause_armed")
        self._alarm(f"operator_pause_armed:seq{int(got.seq)}")
        logger.warning("OPERATOR PAUSE seq %d (issued_at_ms %d): each fragment is paused at its next round boundary "
                       "and stays paused until the operator's resume", int(got.seq), int(got.issued_at_ms))
        return "armed"

    def operator_pause_due(self, fragment_id: int) -> bool:
        """A pause is armed and this fragment's chain has not recorded it (nor a later one)."""
        armed = self._operator_pause_armed
        st = self._states.get(int(fragment_id))
        return bool(armed is not None and st is not None
                    and int(armed.seq) > int((st.meta or {}).get(_operator_pause.META_SEQ, 0)))

    def paused_info(self, fragment_id: int) -> dict | None:
        """`halted_info` plus the pause seq when the record that stopped this fragment is the operator's
        pause, else None (open, sealed, or stopped by its circuit breaker)."""
        info = self.halted_info(fragment_id)
        st = self._states.get(int(fragment_id))
        if info is None or st is None:
            return None
        meta = st.meta or {}
        if int(meta.get(_operator_pause.META_VERSION, -1)) != int(st.version):
            return None
        return dict(info, seq=int(meta.get(_operator_pause.META_SEQ, 0)))

    def commit_operator_pause(self, fragment_id: int, now: float | None = None) -> VersionRecord | None:
        """Write the pause record of a fragment the armed pause is due for and that stands between two
        rounds (the round in flight has closed and `_open_round` opened no next one). Returns the record;
        None when there is nothing to do yet or the record is in flight (the identical record is retried
        by tick())."""
        p = int(fragment_id)
        st = self._states.get(p)
        armed = self._operator_pause_armed
        if (st is None or armed is None or self.operator_pause is None or not self._started or self._stopped
                or not self.operator_pause_due(p) or st.stopped or st.sealed or p in self._inflight
                or self._rounds.get(p) is not None or self.lease is None or self.lease_lost
                or p in self._pending_removals or p in getattr(self, "_handoff_cutover", ())
                or (self._launch_gate is not None and not self._launch_gate.check())):
            return None
        now = self._now(now)
        rnd = _Round(version=int(st.version), fragment_id=p)
        stats = base_record_stats()
        stats.update({
            "n_rejected": 0.0, "halt_consecutive": float(st.halts + 1),
            "step_s_p50": self.published_step_s_p50(p, now), "step_s_measured": self.step_s_p50(p, now),
            "w_full": float(self.w_full), "config_epoch": float(self._frag_epoch[p]),
        })
        stats.update(self.operator_pause.record_stats(armed))
        _ug_stamp = getattr(self.update_guards, "round_stamp_stats", None)
        if callable(_ug_stamp):
            stats.update(_ug_stamp(p, int(st.version) + 1))
        if self.loop_cfg.density_policy:
            stats.update(self._density[p].for_record(int(st.version) + 1).stats())
        record = VersionRecord(
            run_epoch=self.run_epoch, term=int(self.term), fragment_id=p, version=int(st.version) + 1,
            kind=KIND_NOOP, reason=REASON_HALT, digest=st.digest, prev_digest=st.digest, blob_cid="",
            contributors=self._rows(rnd, [], kind=KIND_NOOP, reason=REASON_HALT, cand=None),
            stats=stats, reduction=REDUCTION, code_version=self.code_version, env_digest=self._frag_env_digest[p],
        )
        if not self._commit(st, record, None, None, _operator_pause.HALT_DETAIL, now=now):
            return None
        self._after_commit(p, st, record, _operator_pause.HALT_DETAIL, now)
        return record

    def halted_info(self, fragment_id: int) -> dict | None:
        """What a resume statement must name for this fragment, or None when the fragment is not stopped
        by a recorded halt (open, sealed, stopped for another reason, or a run without the sealed key)."""
        st = self._states.get(int(fragment_id))
        if st is None or not st.stopped or st.sealed:
            return None
        if int((st.meta or {}).get("halt_stop_version", -1)) != int(st.version):
            return None
        return {"fragment_id": int(fragment_id), "run_epoch": int(self.run_epoch),
                "halt_version": int(st.version), "halt_digest": str(st.digest)}

    def _refuse_resume(self, p: int, reason: str, detail: str) -> "_halt_resume.HaltResumeError":
        self._count("trunk_halt_resume_refused")
        self._count(f"trunk_halt_resume_refused:{reason}")
        self._alarm(f"halt_resume_refused:f{p}:{reason}")
        logger.warning("fragment %d: resume statement REFUSED (%s): %s; the fragment stays as it is", p, reason, detail)
        return _halt_resume.HaltResumeError(reason, detail)

    def resume_halted(self, fragment_id: int, statement: Any, now: float | None = None) -> VersionRecord | None:
        """Reopen a fragment the circuit breaker stopped, on the operator's signed statement for exactly
        this halt (run, run epoch, fragment, halted version, digest). The resume is one NOOP record with
        the reason "resume" that carries the signature; with it committed the halt count is zero and the
        next round opens. Returns the record, or None while it is in flight (the identical record is
        retried by tick()). A statement that does not fit is refused (HaltResumeError), counted
        (trunk_halt_resume_refused:<reason>), logged, and changes nothing."""
        p = int(fragment_id)
        if not self._started:
            raise SyncerError("call start() first")
        now = self._now(now)
        if self.halt_resume is None:
            raise self._refuse_resume(p, _halt_resume.REFUSED_NO_OPERATOR_KEY, "this run seals no operator key")
        st = self._states.get(p)
        if st is None:
            raise self._refuse_resume(p, _halt_resume.REFUSED_WRONG_FRAGMENT, "this home does not serve the fragment")
        info = self.halted_info(p)
        if info is None or p in self._inflight:
            raise self._refuse_resume(p, _halt_resume.REFUSED_NOT_HALTED,
                                      f"fragment {p} is not stopped by a recorded halt (version {int(st.version)})")
        try:
            sig = self.halt_resume.check_statement(
                statement, run_epoch=info["run_epoch"], fragment_id=p, halt_version=info["halt_version"],
                halt_digest=info["halt_digest"])
        except _halt_resume.HaltResumeError as exc:
            raise self._refuse_resume(p, exc.reason, str(exc)) from None
        if self.lease is None or self.lease_lost:
            raise SyncerError("lease_lost: cannot resume without a live lease")
        rnd = self._rounds.get(p) or _Round(version=int(st.version), fragment_id=p)
        stats = base_record_stats()
        stats.update({
            _halt_resume.STAT_RESUME: 1.0, "n_rejected": float(len(rnd.rejected)),
            "step_s_p50": self.published_step_s_p50(p, now), "step_s_measured": self.step_s_p50(p, now),
            "w_full": float(self.w_full), "config_epoch": float(self._frag_epoch[p]),
        })
        stats.update(_halt_resume.sig_to_stats(sig))
        _ug_stamp = getattr(self.update_guards, "round_stamp_stats", None)
        if callable(_ug_stamp):
            # sealed recorded guard ledger: every record that is not FINAL carries the ledger time of its round
            stats.update(_ug_stamp(p, int(st.version) + 1))
        if self.loop_cfg.density_policy:
            stats.update(self._density[p].for_record(int(st.version) + 1).stats())
        record = VersionRecord(
            run_epoch=self.run_epoch, term=int(self.term), fragment_id=p, version=int(st.version) + 1,
            kind=KIND_NOOP, reason=_halt_resume.REASON_RESUME, digest=st.digest, prev_digest=st.digest, blob_cid="",
            contributors=self._rows(rnd, [], kind=KIND_NOOP, reason=_halt_resume.REASON_RESUME, cand=None),
            stats=stats, reduction=REDUCTION, code_version=self.code_version, env_digest=self._frag_env_digest[p],
        )
        self._rounds[p] = None
        logger.warning("fragment %d: RESUMED by the operator's statement for the halt at version %d; the resume is "
                       "version %d", p, info["halt_version"], int(record.version))
        if not self._commit(st, record, None, None, now=now):
            return None
        self._after_commit(p, st, record, "", now)
        return record

    def _seed_live(self, now: float) -> None:
        """Every roster member is EXPECTED from the start (review finding 14 /
        Review 4): seeded into the live set with an unreported step time, so
        the first early close waits for each member's first boundary (one
        period at the clock's step time) instead of closing on whoever
        happened to arrive first."""
        if not self.loop_cfg.live_seed_roster:
            return
        for node in self.roster:
            if int(node) in self._live_seed_exclude:
                continue
            self._live.setdefault(int(node), (0.0, now))

    def stop(self) -> None:
        """Operator / restart entry point: abandon open rounds and in-flight
        records and hand the lease back (`transport.release_lease` when
        offered, else `transport.close()`, which stops its renewal) so a
        successor can claim without waiting for the TTL. Restart contract:
        `old.stop()` then `new.start()`; `tick()` on a stopped syncer raises."""
        self._stopped = True
        for p in self.fragments:
            self._rounds[p] = None
            if self._clocks[p].is_open:
                self._clocks[p].abandon()
            self._inflight.pop(p, None)
        release = getattr(self.transport, "release_lease", None)
        close = getattr(self.transport, "close", None)
        try:
            if release is not None and self.lease is not None and not self.lease_lost:
                release(self.lease.credentials())
            elif close is not None:
                close()
        except Exception as exc:  # the successor still gets the lease at expiry
            logger.warning("syncer %s: lease hand-back failed: %s", self.holder, exc)
        self.lease_lost = True
        self._forget_lease_file()
        self._count("trunk_stopped_syncer")

    # -- lease persistence (restart contract) --------------------------------

    def _lease_path(self) -> str | None:
        return os.path.join(self.state_dir, LEASE_FILE) if self.state_dir else None

    def _persist_lease(self, now: float) -> None:
        path = self._lease_path()
        if path is None or self.lease is None:
            return
        remaining = (self.lease.expires_at - now) if self.lease.ttl_s > 0.0 else 0.0
        doc = {
            # keyed by the syncer's STABLE holder id; the relay's view of the holder rides along
            "holder": self.holder, "relay_holder": self.lease.holder,
            "term": int(self.lease.term), "token": self.lease.token,
            "ttl_s": float(self.lease.ttl_s), "expires_wall": (time.time() + remaining) if self.lease.ttl_s > 0.0 else 0.0,
            "run_epoch": self.run_epoch, "fragments": list(self.fragments),
        }
        try:
            _write_atomic(path, canonical_json(doc))
        except OSError as exc:
            logger.warning("syncer %s: could not persist the lease: %s", self.holder, exc)

    def _load_lease(self) -> dict | None:
        path = self._lease_path()
        if path is None or not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as fh:
                doc = json.loads(fh.read().decode("utf-8"))
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

    def _forget_lease_file(self) -> None:
        path = self._lease_path()
        if path is not None and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _represent_lease(self, now: float, *, genesis: Mapping[int, str] | None) -> Lease | None:
        """Re-present the persisted lease of this holder: renew it while it is
        unexpired (renew_lease, or lease(token=) on the S3 shape); on any
        refusal fall back to a plain claim under the same holder id."""
        saved = self._load_lease()
        if not saved or str(saved.get("holder", "")) != self.holder or not saved.get("token"):
            return None
        if int(saved.get("run_epoch", self.run_epoch)) != self.run_epoch:
            return None
        expires_wall = float(saved.get("expires_wall", 0.0) or 0.0)
        if expires_wall and time.time() >= expires_wall:
            self._count("trunk_lease_persisted_expired")
            return None
        creds = {"holder": self.holder, "term": int(saved["term"]), "token": str(saved["token"])}
        renew = getattr(self.transport, "renew_lease", None)
        self._claiming = True
        try:
            if renew is not None:
                grant = renew(creds, self.fragments)
            else:
                grant = self._enrich_grant(self._lease_call(genesis=genesis, token=creds["token"]))
            lease = lease_from_grant(grant, holder=self.holder, now=now)
        except Exception as exc:
            self._count(f"trunk_lease_represent_refused:{_lease_refusal(exc)}")
            return None
        finally:
            self._claiming = False
            self._lease_change = None
        self.lease = lease
        self.lease_lost = False
        self._lease_held_once = True
        self.term = int(lease.term)
        self._count("trunk_lease_represented")
        self._persist_lease(now)
        return lease

    def _lease_call(self, *, genesis: Mapping[int, str] | None, token: str | None):
        """`transport.lease(fragments, genesis=, token=)` with graceful
        degradation for transports that predate either keyword."""
        kwargs: dict[str, Any] = {}
        if genesis:
            kwargs["genesis"] = dict(genesis)
        if token is not None:
            kwargs["token"] = str(token)        # "" = claim afresh; a token = renew it
        self._claiming = True
        try:
            while True:
                try:
                    grant = self.transport.lease(self.fragments, **kwargs)
                    break
                except TypeError as exc:
                    dropped = next((k for k in list(kwargs) if k in str(exc)), None)
                    if dropped is None:
                        raise
                    kwargs.pop(dropped)
        finally:
            self._claiming = False
            self._lease_change = None            # whatever the transport reported was our own call
        return grant

    def _persist_pointer(self, ckpt: Checkpoint) -> None:
        if not self.state_dir:
            return
        path = os.path.join(self.state_dir, POINTER_FILE)
        # read-modify-write of one file for all fragments: one fragment at a time
        with self._shared_state_lock:
            pointer: dict = {}
            if os.path.exists(path):
                try:
                    with open(path, "rb") as fh:
                        pointer = json.loads(fh.read().decode("utf-8")) or {}
                except (OSError, ValueError):
                    pointer = {}
            pointer[str(int(ckpt.fragment_id))] = ckpt.to_dict()
            try:
                _write_atomic(path, canonical_json(pointer))
            except OSError as exc:
                logger.warning("syncer %s: could not persist the checkpoint pointer: %s", self.holder, exc)

    # -- runtime reconfiguration (operator arm flip) ---------------------------

    def configure_density(self, *, rda: float, avg: float | None = None) -> dict:
        """Stage capture policy independently of optimizer configuration.

        A policy is announced by the next not-yet-built committed record, then
        applies to captures based on that record. Existing encoded work retains
        its policy. Files/API retries with unchanged values are idempotent.
        """
        if not self.loop_cfg.density_policy:
            raise SyncerError('density control requires MESH_TRUNK_DENSITY_POLICY=1 on homes and trainers')
        proposed = {}
        for p, control in self._density.items():
            clone = DensityControl(control.active, control.to_dict())
            effective = self._states[p].version + 1 + int(p in self._inflight)
            clone.stage(rda=rda, avg=avg, effective_version=effective)
            proposed[p] = clone
        self._persist_density(proposed)
        self._density = proposed
        return {p: control.to_dict() for p, control in proposed.items()}

    def _persist_density(self, controls=None):
        if self.state_dir and self.loop_cfg.density_policy:
            # One writer at a time: the file is a snapshot of every fragment, and with
            # parallel closes the snapshot written last must be the one taken last.
            with self._shared_state_lock:
                controls = self._density if controls is None else controls
                doc = {'run_epoch': self.run_epoch,
                       'fragments': {p: c.to_dict() for p, c in controls.items()}}
                if self._rc_density_ack is not None:
                    doc['runtime_controls'] = self._rc_density_ack
                _write_atomic(os.path.join(self.state_dir, 'density.json'), canonical_json(doc))

    def _validate_changes(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        from .successor import validate_runtime_changes
        try:
            validate_runtime_changes(changes)
        except ValueError as exc:
            raise SyncerError(str(exc)) from exc
        bad = [k for k in changes if k in RUN_EPOCH_KEYS]
        if bad:
            raise SyncerError(f"run-epoch change refused at runtime (layout / codec / schedule): {sorted(bad)}")
        unknown = [k for k in changes if k not in RECONFIGURABLE]
        if unknown:
            raise SyncerError(f"not reconfigurable at runtime: {sorted(unknown)} (allowed: {RECONFIGURABLE})")
        out: dict[str, Any] = {}
        for k, v in changes.items():
            if k == "memory_mode":
                v = str(v)
                try:
                    from mesh.runtime.trunk_syncer.outer import MEMORY_MODES
                    modes = tuple(MEMORY_MODES)
                except Exception:
                    modes = ()
                if modes and v not in modes:
                    raise SyncerError(f"memory_mode {v!r} not in {modes}")
                current = str(getattr(self._frag_cfg[self.fragments[0]] if self.fragments else self.cfg, "memory_mode", "control"))
                if self._staged is not None and "memory_mode" in self._staged[1]:
                    current = str(self._staged[1]["memory_mode"])
                if v != current and v not in ALLOWED_ARM_TRANSITIONS.get(current, ()):
                    raise SyncerError(f"arm transition {current!r} -> {v!r} is not allowed in production ({ALLOWED_ARM_TRANSITIONS})")
            elif k == "radial_target":
                v = str(v)
                if v not in _RADIAL_TARGETS:
                    raise SyncerError(f"radial_target {v!r} not in {_RADIAL_TARGETS}")
            elif k == "rda_cap_ref":
                v = str(v)
                if v not in _CAP_REFS:
                    raise SyncerError(f"rda_cap_ref {v!r} not in {_CAP_REFS}")
            elif k == "learner_weight":
                v = float(v)
                if not (math.isfinite(v) and v > 0.0):
                    raise SyncerError("learner_weight must be a positive finite number")
            elif k in ("quorum_owners", "min_cohort"):
                v = int(v)
                if v < 1:
                    raise SyncerError(f"{k} must be >= 1")
            elif k == "bounds":
                if isinstance(v, Mapping):
                    v = _bounds_from_dict(v)
                if not isinstance(v, Bounds):
                    raise SyncerError("bounds must be a canonical_root.Bounds")
            out[k] = v
        return out

    def reconfigure(self, **changes) -> int:
        """Stage a validated subset of config changes (RECONFIGURABLE). Each
        home fragment switches to the whole set ATOMICALLY at its next
        version boundary -- after the close of the round that is open now,
        never mid-round -- so the first record computed under the new
        config carries `config_epoch` + 1 and `config_changed.<key>` flags.
        The staged config is persisted beside the lease / checkpoint pointer
        so a restart resumes with it. Run-epoch changes (layout, codec,
        density schedule) are refused. Returns the new config epoch."""
        if not changes:
            return self.config_epoch
        clean = self._validate_changes(changes)
        cfg_changes = {k: v for k, v in clean.items() if k not in ("quorum_owners", "min_cohort", "bounds")}
        if cfg_changes:
            probe_cfg = self._frag_cfg[self.fragments[0]] if self.fragments else self.cfg
            _with_changes(probe_cfg, cfg_changes)              # validates before anything is staged
        self.config_epoch += 1
        merged = dict(self._staged[1]) if self._staged is not None else {}
        merged.update(clean)
        self._staged = (self.config_epoch, merged)
        self._config_changes.update(clean)
        self._config_history.append({"epoch": self.config_epoch, "changes": _plain_changes(clean), "applied": {}})
        self._persist_config()
        self._count("trunk_reconfigure")
        logger.info("syncer %s: config epoch %d staged: %s", self.holder, self.config_epoch, sorted(clean))
        return self.config_epoch

    def _apply_config(self, p: int) -> bool:
        """The staged config becomes this fragment's ACTIVE config (at its
        boundary, or at construction after a restart). Transition matrix
        (review finding 8): Pub and the version chain are untouched; the
        velocities u are KEPT; the controller's r0 stage / EMAs / ramp base
        are KEPT; W_full is RECOMPUTED under the new learner weight; bounds
        are KEPT unless the change names them; the first UPDATE after the
        switch is capped at the last applied norm (switch guard). Returns
        True when a switch was applied."""
        if self._staged is None:
            return False
        epoch, changes = self._staged
        if self._frag_epoch[p] >= epoch:
            return False
        st = self._states[p]
        cfg_changes = {k: v for k, v in changes.items() if k not in ("quorum_owners", "min_cohort", "bounds")}
        if hasattr(self._frag_cfg[p], "config_epoch"):
            cfg_changes["config_epoch"] = int(epoch)     # S1b keys its switch handling (candidate warm-up restart) on it
        if cfg_changes:
            self._frag_cfg[p] = _with_changes(self._frag_cfg[p], cfg_changes)
        if "bounds" in changes:
            self._frag_bounds[p] = changes["bounds"]
            window = max(1, int(changes["bounds"].cumulative_window))
            if st.rms_window.maxlen != window:
                st.rms_window = deque(list(st.rms_window)[-window:], maxlen=window)
        if "quorum_owners" in changes:
            _allow_ownerless = (
                self.loop_cfg.auto_learners
                and not self.loop_cfg.dynamic_roster
                and int(changes["quorum_owners"]) == 0
                and os.environ.get("MESH_TRUNK_ALLOW_OWNERLESS_AUTO_LEARNERS", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            _min_q = 0 if _allow_ownerless else int(getattr(self.bounds, "min_quorum_owners", 1))
            self._frag_quorum[p] = max(int(changes["quorum_owners"]), _min_q)
            self._clocks[p].quorum_owners = self._frag_quorum[p]
        if "min_cohort" in changes:
            self._frag_min_cohort[p] = int(changes["min_cohort"])
            if not self.loop_cfg.small_fleet_cohort:
                self._clocks[p].min_cohort = self._frag_min_cohort[p]
        if "learner_weight" in changes:
            self._frag_learner_weight[p] = float(changes["learner_weight"])   # per fragment: open rounds keep their weights
        self._refresh_w_full(p)
        self._frag_epoch[p] = epoch
        self._frag_changed[p] = tuple(sorted(changes))
        if any(k in changes for k in ("memory_mode", "radial_target", "rda_cap_ref")):
            self._switch_guard[p] = float(st.rms_window[-1]) if len(st.rms_window) else None
        self._frag_env_digest[p] = self._env_digest_for(p)
        for entry in self._config_history:
            if int(entry["epoch"]) == epoch:
                entry.setdefault("applied", {})[str(p)] = int(st.version)
        self._persist_config()
        self._count("trunk_config_applied")
        if all(self._frag_epoch[q] >= epoch for q in self.fragments):
            self._staged = None
        return True

    def _env_digest_for(self, p: int) -> str:
        return blake(canonical_json({
            "loop": self.loop_cfg.to_dict(), "cfg": _config_dict(self._frag_cfg[p]), "bounds": self._frag_bounds[p].to_dict(),
            "reduction": REDUCTION, "config_epoch": self._frag_epoch[p],
            "quorum_owners": self._frag_quorum[p], "min_cohort": self._frag_min_cohort[p],
            "learner_weight": self._frag_learner_weight[p],
        }))

    def _persist_config(self) -> None:
        if not self.state_dir:
            return
        doc = {"run_epoch": self.run_epoch, "config_epoch": self.config_epoch,
               "changes": _plain_changes(self._config_changes), "history": self._config_history}
        try:
            _write_atomic(os.path.join(self.state_dir, CONFIG_FILE), canonical_json(doc))
        except (OSError, ValueError) as exc:
            logger.warning("syncer %s: could not persist the config: %s", self.holder, exc)

    def _restore_config(self) -> None:
        """A restart resumes with the persisted config epoch: from the local
        state directory, or from the config history a restored checkpoint
        carries (a standby has no local file). The changes are staged and
        applied to every fragment immediately (a restart IS a boundary for
        every fragment); the switch guard is NOT re-armed."""
        docs: list[dict] = []
        if self.state_dir:
            path = os.path.join(self.state_dir, CONFIG_FILE)
            if os.path.exists(path):
                try:
                    with open(path, "rb") as fh:
                        doc = json.loads(fh.read().decode("utf-8")) or {}
                    if int(doc.get("run_epoch", -1)) == self.run_epoch:
                        docs.append(doc)
                except (OSError, ValueError):
                    pass
        for st in self._states.values():
            hist = (st.meta or {}).get("config_history")
            if hist:
                docs.append({"config_epoch": max(int(h["epoch"]) for h in hist), "history": hist,
                             "changes": _accumulated_changes(hist)})
        if not docs:
            return
        best = max(docs, key=lambda d: int(d.get("config_epoch", 0)))
        history = [dict(h) for h in best.get("history", [])]
        changes = best.get("changes") or _accumulated_changes(history)
        if not changes:
            return
        clean = self._validate_changes(dict(changes))
        self.config_epoch = int(best.get("config_epoch", len(history) or 1))
        self._config_changes = dict(clean)
        self._config_history = history
        self._staged = (self.config_epoch, dict(clean))
        for p in self.fragments:
            self._apply_config(p)
            self._switch_guard[p] = None
        self._count("trunk_config_restored")

    def checkpoint_pointer(self) -> dict[int, Checkpoint]:
        """The last checkpoint per fragment recorded in the state directory."""
        if not self.state_dir:
            return {}
        path = os.path.join(self.state_dir, POINTER_FILE)
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "rb") as fh:
                pointer = json.loads(fh.read().decode("utf-8")) or {}
        except (OSError, ValueError):
            return {}
        return {int(p): Checkpoint.from_dict(d) for p, d in pointer.items()}

    def _ensure_anchor(self, st: FragmentSyncState) -> bool:
        """The anchor checkpoint for a `0 mod A` version, once."""
        key = (int(st.fragment_id), int(st.version))
        if int(st.version) % self.loop_cfg.absolute_every != 0 or key in self._anchored:
            return True
        return self._checkpoint(st) is not None

    # -- lease -------------------------------------------------------------

    def _hook_transport_lease_change(self) -> None:
        """Chain onto S3's `on_lease_change(grant | None)`: a term change or a
        transport-side loss is flagged and handled on the next tick (the
        callback may run on a transport thread)."""
        t = self.transport
        if not hasattr(t, "on_lease_change"):
            return
        previous = getattr(t, "on_lease_change", None)

        def hook(grant: Any) -> None:
            if self._claiming:
                return                                   # our own claim / renewal is not a foreign change
            if grant is None:
                self._lease_change = "transport_lost"
            else:
                try:
                    term = int(getattr(grant, "term", grant))
                except (TypeError, ValueError):
                    term = None
                if self.lease is not None and term is not None and term != int(self.lease.term):
                    self._lease_change = f"term_changed:{self.lease.term}->{term}"
            if callable(previous):
                previous(grant)

        try:
            t.on_lease_change = hook
        except Exception:  # a read-only attribute: the per-tick view sync still covers it
            pass

    def _transport_lease_view(self) -> dict | None:
        """What the concrete transport knows about its lease (review finding
        3): `current_lease()` -> {holder_id, term, token, expires_in_s |
        ttl_s} when offered, else the `term` / `token` / `lease_ttl_s`
        attributes of S3's RelaySyncerTransport. None when nothing is
        exposed."""
        t = self.transport
        cur = getattr(t, "current_lease", None)
        if callable(cur):
            try:
                view = cur()
            except Exception:
                view = None
            if isinstance(view, Mapping):
                return dict(view)
        term = getattr(t, "term", None)
        if term is None or isinstance(term, bool):
            return None
        view = {
            "term": int(term),
            "token": str(getattr(t, "token", "") or getattr(t, "lease_token", "") or ""),
            "ttl_s": float(getattr(t, "lease_ttl_s", 0.0) or 0.0),
            "holder_id": getattr(t, "holder_id", None),
        }
        # S3's transport: wall-clock expiry of the current grant and its own
        # lost flag (its home extends the expiry WITHOUT rotating the token)
        expires_wall = getattr(t, "lease_expires_at", None)
        if isinstance(expires_wall, (int, float)) and float(expires_wall) > 0.0:
            view["expires_in_s"] = float(expires_wall) - time.time()
        if bool(getattr(t, "lease_lost", False)):
            view["lost"] = True
        return view

    def _enrich_grant(self, grant: Any) -> Any:
        """A bare-term grant is completed from the transport's own lease
        view (token, TTL, holder): the core must see every credential it is
        expected to present."""
        if not isinstance(grant, (int, float)) or isinstance(grant, bool):
            return grant
        view = self._transport_lease_view()
        if not view or int(view.get("term", grant)) != int(grant):
            return grant
        out = {"term": int(grant), "token": view.get("token", ""), "ttl_s": view.get("ttl_s") or view.get("expires_in_s") or 0.0}
        if view.get("holder_id") is not None:
            out["holder_id"] = view["holder_id"]
        return out

    def _transport_manages_renewal(self) -> bool:
        """Only a transport that declares `self_renewing = True` owns the
        renewal timer; the syncer then tracks its view every tick instead of
        renewing (a rotated token is adopted before any of our own calls, so
        a transport that ALSO renews in the background never invalidates the
        credentials we present)."""
        return bool(getattr(self.transport, "self_renewing", False))

    def _sync_lease_from_transport(self, now: float) -> bool:
        """Track a transport-managed lease: a fresh token is adopted, a term
        change or an expiry is terminal. True when the lease is still ours."""
        view = self._transport_lease_view()
        if not view or self.lease is None:
            return True
        term = view.get("term")
        if term is not None and int(term) != int(self.lease.term):
            self._lose_lease(f"term_changed:{self.lease.term}->{int(term)}", now)
            return False
        if view.get("lost"):
            self._lose_lease("transport_lost", now)
            return False
        expires_in = view.get("expires_in_s")
        if expires_in is not None and float(expires_in) <= 0.0:
            self._lose_lease("expired", now)
            return False
        token = str(view.get("token", "") or "")
        ttl = float(view.get("ttl_s") or self.lease.ttl_s or (expires_in or 0.0))
        if token and token != self.lease.token:
            self.lease = Lease(holder=self.lease.holder, term=self.lease.term, token=token, ttl_s=ttl, acquired_at=now)
            self._count("trunk_lease_token_rotated")
            self._persist_lease(now)
        elif expires_in is not None and ttl > 0.0:
            # the transport renewed with the same token: align our expiry to its
            # remaining time (our own renewal then fires only if nobody renews)
            remaining = float(expires_in)
            if remaining > 0.0 and abs((now + remaining) - self.lease.expires_at) > 1e-3:
                self.lease = Lease(holder=self.lease.holder, term=self.lease.term, token=self.lease.token,
                                   ttl_s=ttl, acquired_at=now + remaining - ttl)
        return True

    def _acquire_lease(self, now: float, genesis: Mapping[int, str] | None = None) -> Lease:
        """A FRESH claim under the stable holder id (`token=""`): the relay
        answers the same term with a fresh token while our lease is live,
        term + 1 after it expired (never a re-presentation of a token the
        transport may still hold)."""
        grant = self._enrich_grant(self._lease_call(genesis=genesis, token=""))
        lease = lease_from_grant(grant, holder=self.holder, now=now)
        self.lease = lease
        self.lease_lost = False
        self._lease_held_once = True
        self.term = int(lease.term)
        self._count("trunk_lease_acquired")
        self._persist_lease(now)
        return lease

    def _renew_lease(self, now: float) -> None:
        """Own renewal at half TTL: `renew_lease(credentials)` when offered,
        else `lease(fragments, token=<ours>)` (S3's shape renews a presented
        token)."""
        if self.lease is None:
            return
        renew = getattr(self.transport, "renew_lease", None)
        self._claiming = True
        try:
            if renew is not None:
                grant = renew(self.lease.credentials(), self.fragments)
            elif self.lease.token:
                grant = self._lease_call(genesis=None, token=self.lease.token)
            else:
                return
            lease = lease_from_grant(self._enrich_grant(grant), holder=self.holder, now=now)
        except Exception as exc:
            self._lose_lease(f"renew:{_lease_refusal(exc)}", now)
            return
        finally:
            self._claiming = False
            self._lease_change = None
        if int(lease.term) != int(self.lease.term):
            self._lose_lease("term_changed", now)
            return
        self.lease = lease
        self._count("trunk_lease_renewed")
        self._persist_lease(now)

    def _lose_lease(self, reason: str, now: float) -> None:
        """No live lease (expiry, refusal, a term change under the
        transport): abandon every open round and every in-flight record
        (their term can never commit again; the boxes' offers are ABSENT
        from the next record => full re-credit), stop admitting and
        publishing, and re-claim under the same stable holder id on the next
        ticks (this deployment has no standby). Terminal only after
        `lease_reacquire_max` non-transient re-claim failures. Availability
        outages retry with capped backoff and retain all publication fences."""
        if self.lease_lost:
            return
        self.lease_lost = True
        self._lease_failures = 0
        self._lease_retry_at = 0.0
        self._lease_transient_streak = 0
        self._lease_outage_since = now
        self._count("trunk_lease_lost")
        self._count(f"trunk_lease_lost:{reason}")
        self._alarm(f"lease_lost:{reason}@term{self.term}")
        for p in self.fragments:
            # Abandon the open or in-flight cohort and free this home's slots.
            # Relay dedup may still retain old-term offers for this base version;
            # a new-term NOOP then disposes of their windows by absence, allowing
            # learners to re-credit and offer against the next publication.
            self._seen.forget_slots_at(p, int(self._states[p].version))
            self._rounds[p] = None
            if self._clocks[p].is_open:
                self._clocks[p].abandon()
            self._inflight.pop(p, None)

    def _lease_tick(self, now: float) -> bool:
        """Sync / renew / expire / re-claim; True when publishing is allowed."""
        if not self.fragments:
            return False
        if self.lease is None or self.lease_lost:
            if self._lease_terminal:
                return False
            self.metrics["trunk_lease_outage_s"] = max(0.0, now - self._lease_outage_since) if self._lease_outage_since is not None else 0.0
            self.metrics["trunk_lease_retry_in_s"] = max(0.0, self._lease_retry_at - now)
            if now < self._lease_retry_at:
                return False
            try:
                self._acquire_lease(now)
            except Exception as exc:
                reason = _lease_refusal(exc)
                self._count(f"trunk_lease_refused:{type(exc).__name__}")
                self._count(f"trunk_lease_refused:{reason}")
                if _is_retryable_lease_transport_error(exc):
                    self._lease_transient_streak += 1
                    delay = min(15.0, 0.5 * 2 ** min(self._lease_transient_streak, 5))
                    self._lease_retry_at = now + delay
                    self.metrics["trunk_lease_retry_in_s"] = delay
                    self._count("trunk_lease_transport_retry")
                    return False
                self._lease_transient_streak = 0
                # Waiting for a predecessor's lease ("held") or a mid-rebalance dynamic home-map
                # cutover ("mixed_homes" when dynamic_homes/allow_empty_fragments is active) is
                # transient and resolves once the departing fragment detaches — never permanent.
                _transient_cutover = (reason == "held") or (
                    reason == "mixed_homes" and bool(getattr(self, "_allow_empty_fragments", False))
                )
                if not _transient_cutover:
                    self._lease_failures += 1
                    if self._lease_failures >= int(self.loop_cfg.lease_reacquire_max):
                        self._lease_terminal = True
                        self._alarm(f"lease_lost_terminal:{reason}@term{self.term}:{self._lease_failures}failures")
                return False
            self._lease_failures = 0
            self._lease_retry_at = 0.0
            self._lease_transient_streak = 0
            self._lease_outage_since = None
            self.metrics["trunk_lease_retry_in_s"] = 0.0
            self.metrics["trunk_lease_outage_s"] = 0.0
            if self._lease_held_once and self.metrics.get("trunk_lease_lost", 0.0):
                self._alarm(f"lease_reacquired:{self.term}")
            for p in self.fragments:
                st = self._states[p]
                if not self._ensure_anchor(st):
                    self._alarm(f"anchor_missing:f{p}@v{st.version}")
                if not st.stopped and not st.sealed and self._rounds[p] is None:
                    self._open_round(p, now)
            return True
        # the transport's own view first: a rotated token is adopted, a term
        # change or an expiry is a loss (re-claimed next tick)
        change, self._lease_change = self._lease_change, None
        if change:
            self._lose_lease(change, now)
            return False
        if not self._sync_lease_from_transport(now):
            return False
        if self._transport_manages_renewal():
            return True
        if self.lease.expired(now):
            self._lose_lease("expired", now)
            return False
        if self.lease.renew_due(now):
            self._renew_lease(now)
            if self.lease_lost:
                return False
        return True

    def _call_with_lease(self, fn: Callable, *args, **kw):
        """Present the lease credentials to a transport call; a transport
        that predates the lease contract is called without them (counted)."""
        creds = self.lease.credentials() if self.lease is not None else None
        try:
            return fn(*args, lease=creds, **kw)
        except TypeError as exc:
            if "lease" not in str(exc):
                raise
            self._count("trunk_transport_without_lease_kw")
            return fn(*args, **kw)

    def _now(self, now: float | None) -> float:
        return float(self._clock() if now is None else now)

    def _count(self, key: str, n: float = 1.0) -> None:
        self.metrics[key] = self.metrics.get(key, 0.0) + n

    # -- manual runtime controls (mesh/runtime/runtime_controls.py) -----------

    @property
    def runtime_controls(self):
        """The syncer's `RuntimeControls` (None when no file path resolves)."""
        return self._runtime_controls

    def _poll_runtime_controls(self, now: float) -> None:
        """Rate-limited (>= 1 s of the syncer clock between stats) re-read of
        the controls file; never raises. Logs `runtime_controls_applied` on
        every change of the active set and seeds the reset ledger from the
        last committed records once (restart-safe idempotency)."""
        rc = self._runtime_controls
        if rc is None:
            return
        if self._rc_last_poll_at is not None and (now - self._rc_last_poll_at) < 1.0:
            return
        self._rc_last_poll_at = now
        if not self._rc_reset_seeded:
            self._rc_reset_seeded = True
            for p in self.fragments:
                for rec in reversed(self._records.get(p, ())):
                    if rec.kind == KIND_UPDATE and f"{RC_PIN_PREFIX}sequence" in rec.stats:
                        seq = int(rec.stats[f"{RC_PIN_PREFIX}sequence"])
                        for cls in sorted(self._states[p].u):
                            if float(rec.stats.get(f"{RC_PIN_PREFIX}{cls}.reset", 0.0)) == 1.0:
                                self._rc_reset_applied.setdefault((p, cls), seq)
                        break
        if rc.safe_poll(None):
            self._count("trunk_runtime_controls_changes")
        rc.note_expiry_step_unavailable()
        if rc.note_applied(None, extra={"holder": self.holder}):
            self._count("trunk_runtime_controls_applied")
        self.metrics["trunk_runtime_controls_sequence"] = float(rc.sequence)
        self.metrics["trunk_runtime_controls_active"] = float(len(rc.active(None)))
        self._apply_density_control()

    def _apply_density_control(self) -> None:
        """runtime_controls ``density`` entry (2026-09-16): stage a NEW
        committed capture policy through `configure_density` -- announced by
        the next not-yet-built record, pinned by the captures based on it; an
        in-flight publication and every already-captured offer keep theirs.
        A cleared/expired entry re-stages the sealed schedule value for the
        head version.  Once per (rda, avg) value; never raises."""
        rc = self._runtime_controls
        if rc is None or not self.loop_cfg.density_policy or not self._density or rc.read_unconfirmed:
            return
        from mesh.runtime.runtime_controls import ENTRY_DENSITY
        entry = rc.active(None).get(ENTRY_DENSITY)
        if entry is None and int(rc.sequence) == 0 and (self._rc_density_ack or {}).get('source') != 'override':
            # No controls document has ever been accepted and the current policy did not
            # come from one: a policy released through the home API stays as it is (legacy
            # successor behaviour, also across a home restart). A restored override whose
            # document is gone falls through and reverts to the sealed schedule (review N3:
            # `clear --density` is the revert path; deleting the file behaves the same).
            return
        if entry is None:
            head = max(int(self._states[p].version) for p in self._density)
            step = head * int(self.cfg.H)
            rda, avg = float(self.cfg.density_at_step(step)), float(self.cfg.sensitive_density_at_step(step))
            key = None
        else:
            rda, avg = float(entry.rda), None if entry.avg is None else float(entry.avg)
            key = (rda, avg)
        matches = all((c.pending or c.active).rda == rda and
                      (avg is None or (c.pending or c.active).avg == avg) for c in self._density.values())
        changed = key != self._rc_density_applied or not matches
        ack_sequence = int((self._rc_density_ack or {}).get('sequence', 0))
        if not changed and ack_sequence == rc.sequence:
            return
        retry_key = (rc.sequence, key)
        now = self._now(None)
        if retry_key == self._rc_density_retry_key and now < self._rc_density_retry_at:
            return
        if retry_key != self._rc_density_retry_key:
            self._rc_density_retry_delay = 1.0
        old_ack = self._rc_density_ack
        try:
            # Include the acknowledgement in the same atomic file as the policy.
            self._rc_density_ack = {'sequence': int(rc.sequence), 'rda': rda, 'avg': avg,
                                    'source': 'sealed' if entry is None else 'override'}
            staged = self.configure_density(rda=rda, avg=avg)
        except Exception as exc:  # never acknowledge a failed stage; retry at 1..30 s
            self._rc_density_ack = old_ack
            self._rc_density_retry_key = retry_key
            self._rc_density_retry_at = now + self._rc_density_retry_delay
            self._rc_density_retry_delay = min(30.0, self._rc_density_retry_delay * 2)
            logger.warning("syncer %s runtime_controls_density_FAILED sequence=%d rda=%s avg=%s retry_s=%s err=%s: %s",
                           self.holder, int(rc.sequence), rda, avg, self._rc_density_retry_at - now,
                           type(exc).__name__, exc)
            return
        self._rc_density_retry_key = None
        self._rc_density_retry_at = 0.0
        self._rc_density_applied = key
        if changed:
            self._count("trunk_runtime_controls_density")
            effective = {p: (c.get("pending") or c.get("active") or {}).get("effective_version") for p, c in staged.items()}
            logger.warning("syncer %s runtime_controls_density sequence=%d rda=%s avg=%s effective_version=%s%s",
                           self.holder, int(rc.sequence), rda, avg, effective,
                           "" if entry is not None else " (entry cleared: sealed schedule)")

    def _filter_outer_controls(self, active: dict[str, Any]) -> dict[str, Any]:
        """Refused entries are absent from both application and active telemetry."""
        from mesh.runtime.lambda_seal import lambda_seal_active
        if lambda_seal_active():
            for name in ('outer_momentum', 'outer_momentum_avg'):
                if name not in active:
                    continue
                key = (int(self._runtime_controls.sequence), name)
                if key not in self._rc_refused:
                    self._rc_refused.add(key)
                    logger.warning("runtime_controls_refused=%s sequence=%d: live %s forbidden by lambda seal",
                                   name, key[0], name)
                active.pop(name)
        return active

    def _outer_controls_for(self, p: int) -> tuple[dict[str, Any] | None, int]:
        """(class -> OuterMomentumControl, document sequence) for fragment
        `p` right now: `outer_momentum` -> rda, `outer_momentum_avg` -> avg;
        a `reset` already committed for this (fragment, class, sequence) is
        dropped from the control passed down. None when inert."""
        rc = self._runtime_controls
        if rc is None:
            return None, 0
        active = rc.active(None)
        if not active:
            return None, 0
        from dataclasses import replace as dc_replace
        from mesh.runtime.runtime_controls import ENTRY_OUTER_MOMENTUM, ENTRY_OUTER_MOMENTUM_AVG

        out: dict[str, Any] = {}
        for name, cls in ((ENTRY_OUTER_MOMENTUM, CLS_RDA), (ENTRY_OUTER_MOMENTUM_AVG, CLS_AVG)):
            ctrl = active.get(name)
            if ctrl is None:
                continue
            if not getattr(ctrl, "overrides", True):
                continue
            if getattr(ctrl, "reset", False) and self._rc_reset_applied.get((int(p), cls)) == int(rc.sequence):
                ctrl = dc_replace(ctrl, reset=False)
                if not getattr(ctrl, "overrides", True):
                    continue
            out[cls] = ctrl
        return (out or None), int(rc.sequence)

    def head(self, fragment_id: int) -> tuple[int, str]:
        st = self._states[int(fragment_id)]
        with st.lock:
            return int(st.version), str(st.digest)

    def state(self, fragment_id: int) -> FragmentSyncState:
        return self._states[int(fragment_id)]

    def digests(self, fragment_id: int) -> dict:
        """The replayable-state digests of one home fragment: {pub, pub_bytes,
        u, controller, version} (stable public accessor; the soak harness
        compares it across a restart + replay)."""
        st = self._states[int(fragment_id)]
        with st.lock:
            return st.digests(self.ctl_codec)

    def _alarm(self, text: str) -> None:
        self.alarms.append(text)
        logger.error("syncer %s ALARM %s", self.holder, text)

    def records(self, fragment_id: int) -> tuple[VersionRecord, ...]:
        return tuple(self._records[int(fragment_id)])

    def checkpoints(self, fragment_id: int) -> tuple[Checkpoint, ...]:
        return tuple(self._checkpoints[int(fragment_id)])

    def clock(self, fragment_id: int) -> RoundClock:
        return self._clocks[int(fragment_id)]

    def is_stopped(self, fragment_id: int) -> bool:
        return bool(self._states[int(fragment_id)].stopped)

    def snapshot(self) -> dict:
        out = dict(self.metrics)
        out["heads"] = {p: self.head(p) for p in self.fragments}
        out["clocks"] = {p: self._clocks[p].snapshot() for p in self.fragments}
        out["stopped"] = [p for p in self.fragments if self._states[p].stopped]
        out["sealed"] = [p for p in self.fragments if self._states[p].sealed]
        out["inflight"] = sorted(self._inflight)
        out["alarms"] = list(self.alarms)
        out["started"] = self._started and not self._stopped
        out["holder"] = self.holder
        out["state_dir"] = self.state_dir
        out["config_epoch"] = self.config_epoch
        out["config_epochs"] = dict(self._frag_epoch)
        out["config_staged"] = sorted(self._staged[1]) if self._staged is not None else []
        out["heard"] = sorted(self._heard)
        out["silent"] = sorted(self._silent)
        out["lease_terminal"] = self._lease_terminal
        out["term"] = self.term
        out["lease_lost"] = self.lease_lost
        out["w_full"] = self.w_full
        out['density_policy'] = {p: c.to_dict() for p, c in self._density.items()}
        out["deadline_participation"] = {
            p: {n: {
                "eligible": bool(self._participation.get((p, n)) and self._participation[p, n].eligible),
                "successes": self._participation[p, n].successes if (p, n) in self._participation else 0,
                "misses": self._participation[p, n].misses if (p, n) in self._participation else 0,
            } for n in self.roster}
            for p in self.fragments
        }
        return out

    # -- round management --------------------------------------------------

    def _router_fragment(self, p: int) -> bool:
        return self._required.get(p) == ("router_avg",)

    def _router_pub_f32(self, p: int, st: FragmentSyncState) -> torch.Tensor:
        cache = getattr(self, "_router_pub_cache", None)
        if cache is None:
            cache = self._router_pub_cache = {}
        with st.lock:
            key = (int(st.version), str(st.digest))
            hit = cache.get(p)
            if hit is None or hit[0] != key:
                hit = cache[p] = (key, st.pub.detach().to(device="cpu", dtype=torch.float32).reshape(-1))
        return hit[1]

    def _clock_step_s_seed(self) -> float:
        """Seed of a fragment clock's step EMA. Default: the sealed
        ``step_s_init``. With a sealed ``initial_round_window_s`` the FIRST
        window is that long (seed = window / H) and the EMA then adapts to the
        live learner cadence as usual."""
        lc = self.loop_cfg
        window = float(getattr(lc, "initial_round_window_s", 0.0) or 0.0)
        if window > 0.0:
            return max(1e-3, min(float(lc.step_s_init), window / float(max(1, int(lc.H)))))
        return float(lc.step_s_init)

    def _coverage_active(self) -> bool:
        return bool(getattr(self.loop_cfg, "coverage_spread", False)) and int(self.loop_cfg.max_cohort_per_round) > 0

    def _coverage_plan(self, p: int, version: int, digest: str) -> tuple[int, int, str] | None:
        """``(strata, rotation start, salt)`` of the round that opens at
        ``version``: what this home stamped when it closed the round before;
        one stratum at genesis; after a restart or an adoption, the stamp of
        the record that created ``version`` with the digest of the rotation's
        first version as salt. None when that cannot be rebuilt (the record or
        the rotation's first record is not held): the round then runs without
        the schedule and its unstamped record starts a new rotation."""
        from mesh.runtime.trunk_syncer import coverage as COV
        hit = self._cov_plan.get((int(p), int(version)))
        if hit is not None:
            return hit
        if int(version) <= 0:
            return COV.genesis_strata(int(getattr(self.loop_cfg, "coverage_min_strata", 0))), 0, str(digest)
        by_version = {int(rec.version): rec for rec in (self._records.get(p) or ())}
        rec = by_version.get(int(version))
        if rec is None:
            return None
        strata, start = COV.plan_from_stats(getattr(rec, "stats", None), int(version))
        if start == int(version):
            return strata, start, str(digest)
        if start == 0:
            # the rotation that starts at genesis: no record exists for version 0; its salt is the
            # genesis digest, which the record of version 1 names as the digest it extends
            one = by_version.get(1)
            return None if one is None else (strata, start, str(one.prev_digest))
        first = by_version.get(start)
        if first is None:
            return None
        return strata, start, str(first.digest)

    def _coverage_sync_roster(self, now: float) -> None:
        with self._shared_state_lock:
            added = self._cov_added_at
            for node in list(self.roster):
                added.setdefault(int(node), float(now))
            if len(added) > len(self.roster):
                for node in [n for n in list(added) if n not in self.roster]:
                    added.pop(node, None)

    def _coverage_scheduled(self, p: int, version: int, node_id: int, strata: int, salt: str,
                            rotation_opened_at: float, rotation_start: int = -1) -> bool:
        """The home's side of the schedule. Owners carry the quorum and are
        always scheduled. With more than one stratum a learner must have been
        in this home's roster before the rotation opened: its salt did not
        exist yet, so the learner's identity cannot have been chosen for it.
        The rotation that starts at version 0 is the exception (nobody is
        admitted before it, and its salt, the genesis digest, is public)."""
        from mesh.runtime.trunk_syncer import coverage as COV
        member = self.roster.get(int(node_id))
        if member is not None and member.owner:
            return True
        if int(strata) <= 1:
            return True
        if int(rotation_start) != 0 and math.isfinite(float(rotation_opened_at)):
            added_at = self._cov_added_at.get(int(node_id))
            if added_at is None or added_at > float(rotation_opened_at):
                return False
        return COV.scheduled(str(salt), int(p), int(version), int(node_id), int(strata))

    def _open_round(self, p: int, now: float) -> None:
        if self._launch_gate is not None and not self._launch_gate.check():
            return
        st = self._states[p]
        if getattr(st, "_replayed_halt_resumes", None):
            # whatever path opens the round (start, adoption, a lease taken later, a reopened orphan): a
            # resume record this home replayed is verified first, and an unsigned one leaves the fragment stopped
            self._settle_replayed_resumes(p)
            if st.stopped:
                return
        if self._operator_pause_armed is not None and self.operator_pause_due(p):
            return                                # sealed operator_pause: the pause record comes instead of a round
        self._round_w_full[p] = self._frag_w_full[p]
        self._timely_offers[p].clear()
        if getattr(self, "_quorum_held", None) and int(self._quorum_held.get(p, (int(st.version), 0.0))[0]) != int(st.version):
            self._quorum_held.pop(p, None)          # the held round is over
        acc = None
        if self._fold_at_intake_active() and not self._router_fragment(p) and self.views.get(p) and self._frag_cfg.get(p) is not None:
            from mesh.runtime.trunk_syncer.merge import IncrementalRoundAccumulator
            cap_k = int(self.loop_cfg.max_cohort_per_round)
            spool_cap = (
                max(512 * 1024 * 1024, max(1, cap_k or 64) * 24 * 1024 * 1024)
                if self.loop_cfg.streaming_intake_decode
                else None
            )
            acc = IncrementalRoundAccumulator(
                p, int(st.version), self._frag_cfg[p], self.views[p],
                blob_fetcher=getattr(self.transport, "fetch_blob", None),
                max_spool_bytes=spool_cap,
            )
        prev_rnd = self._rounds.get(p)
        if prev_rnd is not None and prev_rnd.accumulator is not None and hasattr(prev_rnd.accumulator, "close"):
            prev_rnd.accumulator.close()
        primary_stratum: set[int] = set()
        cap_k = int(self.loop_cfg.max_cohort_per_round)
        cov_m, cov_rot, cov_salt, cov_started = 0, 0, "", 0.0
        if self._coverage_active():
            self._coverage_sync_roster(now)
            plan = self._coverage_plan(p, int(st.version), str(st.digest))
            if plan is not None:
                cov_m, cov_rot, cov_salt = int(plan[0]), int(plan[1]), str(plan[2])
                rot_state = self._cov_rot.get(p)
                if rot_state is None or rot_state["rot"] != cov_rot or rot_state["m"] != cov_m:
                    # The first rotation this home runs for a fragment (after an adoption, a hand-back or
                    # a restart) is one it did not see open: it cannot tell who was admitted before the
                    # rotation opened, and at that moment it may not have loaded its roster at all. Its
                    # own first-seen times would then exclude every learner, the round would admit
                    # nobody and wait for the hard close. For that rotation the home schedules by class
                    # only (opened_at = infinity); from the next rotation on, which it opens itself, the
                    # admitted-before rule applies again.
                    witnessed = rot_state is not None
                    rot_state = self._cov_rot[p] = {
                        "rot": cov_rot, "m": cov_m, "opened_at": (float(now) if witnessed else math.inf),
                        "arrivals": set(), "late": set(),
                    }
                cov_started = float(rot_state["opened_at"])
        if cov_m > 0:
            pass                 # the sealed schedule replaces the roster-ordered primary stratum
        elif cap_k > 0:
            lmap = self._last_merged_version.setdefault(p, {})
            pool_nids = sorted(self._live_roster(p, now))
            if len(pool_nids) < cap_k and len(self.roster) > len(pool_nids):
                pool_nids = sorted(self.roster)
            if len(pool_nids) > cap_k:
                ordered_pool = sorted(
                    pool_nids,
                    key=lambda nid: (lmap.get(int(nid), -1), _stratum_mix(p, int(st.version), int(nid))),
                )
                chosen = list(ordered_pool[:cap_k])
                need_owners = int(self._frag_quorum.get(p, 0))
                if need_owners > 0:
                    chosen_owners = [n for n in chosen if (m := self.roster.get(n)) is not None and m.owner]
                    if len(chosen_owners) < need_owners:
                        extra_owners = [
                            n for n in ordered_pool[cap_k:]
                            if (m := self.roster.get(n)) is not None and m.owner
                        ][: (need_owners - len(chosen_owners))]
                        if extra_owners:
                            non_owners_in_chosen = [
                                n for n in reversed(chosen)
                                if not ((m := self.roster.get(n)) is not None and m.owner)
                            ]
                            drop_set = set(non_owners_in_chosen[: len(extra_owners)])
                            chosen = [n for n in chosen if n not in drop_set] + extra_owners
                primary_stratum = set(chosen)
            else:
                primary_stratum = set(pool_nids)
        self._rounds[p] = _Round(
            version=int(st.version), fragment_id=p, accumulator=acc, open_seq=int(self._frag_seq.get(p, 0)),
            primary_stratum=primary_stratum, cov_m=int(cov_m), cov_rot=int(cov_rot), cov_salt=str(cov_salt),
            cov_started=float(cov_started),
        )
        if cov_m > 0:
            for key in [k for k in self._cov_plan if k[0] == int(p) and k[1] < int(st.version)]:
                del self._cov_plan[key]
        if self.loop_cfg.small_fleet_cohort:
            # Initial incarnations (including startup liveness seeds) have no
            # cooldown. Only bumps and returns from silence wait one period.
            period = self._clocks[p].period()
            eligible = 0
            for node in self._live_roster(p, now):
                key = (node, int(self.roster[node].incarnation))
                first = self._cohort_first_heard.get(key)
                probation = key in self._cohort_bumped or key in self._cohort_silent_returned
                if first is None or not probation or now - first >= period:
                    eligible += 1
            eff = max(1, min((eligible + 1) // 2, self._frag_min_cohort[p]))
            self._round_min_cohort[p] = eff
            self._round_cohort_eligible[p] = eligible
            self._clocks[p].min_cohort = eff
        if self.loop_cfg.p1_partial and not self._router_fragment(p):
            periods = getattr(self, '_p1_next_periods', {})
            period_s = periods.pop((p, int(st.version)), self._clocks[p].period())
            self._clocks[p].open(int(st.version), now, period_s=period_s)
        else:
            self._clocks[p].open(int(st.version), now)
        if self.loop_cfg.p1_partial and not self._router_fragment(p):
            stamp = (st.meta or {}).get('p1_hard_s')
            if stamp is not None and (st.meta or {}).get('p1_hard_version') == int(st.version):
                self._clocks[p].hard_s = max(self._clocks[p].period_s, float(stamp))
        self._seen.forget_slots_below(p, int(st.version))

    def tick(self, now: float | None = None, *, max_closes: int = 0) -> list[VersionRecord]:
        """One loop iteration, in this order: lease housekeeping; retry of
        any in-flight record; pull + admit everything the relay holds (an
        envelope is judged against the head it was built for: the close is
        the SYNCER's event, so whatever reached the relay before it belongs
        to the round, including an envelope on the period grid); then every
        round whose clock says so closes at the captured `now`. Returns the
        records committed this tick."""
        if not self._started:
            raise SyncerError("call start() first")
        if self._stopped:
            raise SyncerError("stopped")
        now = self._now(now)
        out: list[VersionRecord] = []
        if not self._lease_tick(now):
            return out
        if self._launch_gate is not None:
            if not self._launch_gate.check():
                if self._launch_held_at is None:
                    self._launch_held_at = now
                self._count('trunk_start_line_held')
                self._poll_pending_checkpoints(now)
                return out
            if self._launch_held_at is not None:
                held = max(0., now - self._launch_held_at)
                for clock in self._clocks.values():
                    if clock.is_open:
                        clock.opened_at += held
                        if clock.cohort_met_at is not None:
                            clock.cohort_met_at += held
                    for table in (clock.last_send, clock._node_last):
                        for key in table:
                            table[key] += held
                    for table in (clock._reported, clock._cadence):
                        for key, (value, at) in list(table.items()):
                            table[key] = (value, at + held)
                self._live = {node: (pace, at + held) for node, (pace, at) in self._live.items()}
                self._cohort_first_heard = {key: at + held for key, at in self._cohort_first_heard.items()}
                self._started_at += held
                if self._last_close_at is not None:
                    self._last_close_at += held
                self._launch_held_at = None
            for p in self.fragments:
                if (self._rounds[p] is None and p not in self._inflight
                        and not self._states[p].stopped and not self._states[p].sealed):
                    self._open_round(p, now)
        for p in self.fragments:
            rec = self._retry_inflight(p, now)
            if rec is not None:
                out.append(rec)
        if bool(getattr(self.loop_cfg, "parallel_fragment_close", False)):
            self._reopen_orphans(now)
        if self.roster_tracker is not None and self.loop_cfg.dynamic_roster:
            self.roster_tracker.sync_to_syncer(self)
        self._ingest(now)
        self._check_silent(now)
        self._poll_runtime_controls(now)
        out.extend(self._close_due(now, max_closes=max_closes))
        self._poll_pending_checkpoints(now)
        return out

    def _reopen_orphans(self, now: float) -> None:
        """A fragment left with no round by a close that raised after its
        commit (the record is durable, the post-commit work was cut short)
        gets its next round here; nothing else would ever open one."""
        for p in self.fragments:
            st = self._states[p]
            if (self._rounds.get(p) is None and p not in self._inflight and not st.stopped and not st.sealed
                    and not self.lease_lost and p not in self._pending_removals
                    and p not in self._handoff_cutover and not self._clocks[p].is_open):
                self._count("trunk_round_reopened")
                self._alarm(f"round_reopened_after_failed_close:f{p}@v{st.version}")
                self._open_round(p, now)

    def _poll_pending_checkpoints(self, now: float) -> None:
        """Replication is asynchronous (S3): a checkpoint whose ack said
        `pending` is durable -- and retained against -- only once
        `checkpoint_state` reports ckpt_min_replicas; the commit path never
        waits. Past `ckpt_wait_s` (or on `partial`) it is alarmed as
        under-replicated and never retained against."""
        if not self._pending_ckpts:
            return
        state_of = getattr(self.transport, "checkpoint_state", None)
        need = int(self.loop_cfg.ckpt_min_replicas)
        for key in list(self._pending_ckpts):
            p, version = key
            deadline = self._pending_ckpts[key]
            state = None
            if callable(state_of):
                try:
                    state = state_of(p, version)
                except Exception as exc:
                    logger.warning("fragment %d version %d: checkpoint_state failed: %s", p, version, exc)
            if isinstance(state, Mapping):
                replication = str(state.get("replication", ""))
                replicas = int(state.get("replicas", 0) or 0)
                if bool(state.get("stored", True)) and (replicas >= need or replication in ("done", "none")):
                    self._pending_ckpts.pop(key, None)
                    self._retain(p, version)
                    self._count("trunk_checkpoint_replicated")
                    continue
                if replication == "partial":
                    self._pending_ckpts.pop(key, None)
                    self._count("trunk_checkpoint_underreplicated")
                    self._alarm(f"checkpoint_underreplicated:f{p}@v{version}:replicas={replicas}:partial")
                    continue
            if now >= deadline:
                self._pending_ckpts.pop(key, None)
                self._count("trunk_checkpoint_underreplicated")
                self._alarm(f"checkpoint_underreplicated:f{p}@v{version}:timeout")

    def _retain(self, p: int, version: int) -> None:
        try:
            self.transport.retain_until(p, max(0, version - 1) if self._router_fragment(p) else version)
        except Exception as exc:
            self._count("trunk_retain_failed")
            logger.warning("fragment %d version %d: retain_until failed: %s", p, version, exc)

    # -- transitions (WP F) ------------------------------------------------

    def note_transition(self, node: int, *, remaining_s: float | None, now: float | None = None) -> None:
        """A box announced (or cleared, ``remaining_s`` None) a bounded
        ``transitioning`` state: for ``remaining_s`` it is alive but
        excused from every timing expectation of this home (silence, early
        close, late streaks, hard-close references, step samples)."""
        now = self._now(now)
        node = int(node)
        if remaining_s is None or float(remaining_s) <= 0.0:
            # An explicit clear ("I am stepping again": the heartbeat dropped
            # its record) is a liveness signal, NOT the end of the excuse.
            # The excuse ends with the box's next envelope or at its
            # deadline (the record's deadline covers the rebuild AND the
            # first boundary at the new cadence): a resuming box's next
            # envelope can be a full boundary away at a slower step time,
            # far beyond the 2-period silence horizon measured from its last
            # pre-transition envelope (start025 gate, real classes:
            # phase_advance / mixed_phase_overlap declared every resuming box
            # silent on the spot). Refresh its heard time only.
            if node in self._transition_until:
                heard = self._live.get(node)
                if heard is not None:
                    self._live[node] = (float(heard[0]), now)
                self._count("trunk_transition_cleared")
            return
        until = now + float(remaining_s)
        self._transition_until[node] = until
        for clock in self._clocks.values():
            clock.note_transition(node, until=until, now=now)
        self._count("trunk_transition_excused")

    def reinit_step(self, step_s: float) -> None:
        """2.7: re-initialise every fragment clock's period estimate from a
        qualified new-phase estimate (the phase table's expected step time
        once the fleet has moved), instead of EMA-blending the old phase
        away over many rounds."""
        for clock in self._clocks.values():
            clock.reinit_step(float(step_s))
        self._count("trunk_period_reinit")

    def _transition_excused(self, node: int, now: float) -> bool:
        until = self._transition_until.get(int(node))
        if until is None:
            return False
        if now >= until:
            self._transition_until.pop(int(node), None)
            self._count("trunk_transition_expired")
            self._alarm(f"transition_expired:n{int(node)}")
            return False
        return True

    def _check_silent(self, now: float) -> None:
        """A roster member unheard for the live horizon (2 periods) raises
        `silent` once and leaves the live set (it no longer holds an early
        close) but stays EXPECTED: its absences keep counting against the
        roster in the late accounting. A member in a bounded transition is
        excused (WP F): neither silent nor expected until its deadline."""
        if not self.fragments:
            return
        horizon = max(self._clocks[p].horizon_s() for p in self.fragments)
        evict_mult = float(self.loop_cfg.evict_silent_periods)
        if evict_mult <= 0.0 and self.loop_cfg.dynamic_roster:
            evict_mult = float(self.loop_cfg.live_horizon_periods)
        evict_horizon = (
            max(self._clocks[p].period() for p in self.fragments) * evict_mult
            if evict_mult > 0.0
            else 0.0
        )
        evicted_any = False
        for node in list(self.roster):
            heard = self._live.get(int(node))
            if heard is None and int(node) in self._live_seed_exclude:
                continue        # a spare join slot that never started is not silent
            if self._transition_excused(int(node), now):
                continue
            last = heard[1] if heard is not None else self._started_at
            quiet = (now - last) > horizon
            if quiet and node not in self._silent:
                self._silent.add(int(node))
                self._count("trunk_silent")
                self._alarm(f"silent:n{node}")
            elif not quiet and node in self._silent:
                self._silent.discard(int(node))
                self._count("trunk_silent_recovered")
            member = self.roster.get(int(node))
            can_evict_silent = (
                member is not None
                and (not bool(member.owner) or (self.roster_tracker is not None and self.loop_cfg.dynamic_roster))
            )
            if (
                evict_horizon > 0.0
                and can_evict_silent
                and (now - last) > evict_horizon
            ):
                self.evict_node(int(node))
                if self.roster_tracker is not None:
                    if hasattr(self.roster_tracker, "mark_silently_departed"):
                        self.roster_tracker.mark_silently_departed(int(node))
                    else:
                        self.roster_tracker.forget_synced(int(node))
                evicted_any = True
                self._count("trunk_silent_evicted")
        if evicted_any:
            self._refresh_w_full()

    def close_gap_s(self) -> float:
        """Minimum spacing between consecutive closes on this home (0 = off)."""
        lc = self.loop_cfg
        if float(lc.close_gap_factor) <= 0.0 or not self.fragments:
            return 0.0
        if self._coverage_active() and float(lc.fixed_round_clock_s) > 0.0:
            # The gap re-creates the one-fragment-per-learner-step stagger of a
            # fleet that sweeps in lockstep. Under the sealed coverage schedule
            # rounds are spaced by the fixed clock and learners follow versions,
            # so the gap would only serialise this home's closes (and switch
            # the parallel close off).
            return 0.0
        ema = statistics.median([float(self._clocks[p].step_ema) for p in self.fragments])
        return float(lc.close_gap_factor) * (float(lc.H) / float(len(self.fragments))) * ema

    def _close_due(
        self,
        now: float,
        fragment_ids: Sequence[int] | None = None,
        *,
        max_closes: int = 0,
    ) -> list[VersionRecord]:
        out: list[VersionRecord] = []
        gap = self.close_gap_s()
        gap_blocked = gap > 0.0 and self._last_close_at is not None and now - self._last_close_at < gap
        newly_adopted = getattr(self, "_newly_adopted", ())
        urgent = self._pending_removals | set(newly_adopted)
        held_ready: set[int] = set()
        if getattr(self, "_quorum_held", None):   # a home built without the constructor holds no round
            # A round that was kept open past its hard close for its owner quorum and now has it is
            # overdue already: it closes ahead of the stagger between this home's closes.
            held_ready = {fp for fp in self._quorum_held if self._quorum_hold_ready(fp)}
            urgent = urgent | held_ready
        if gap_blocked and not urgent:
            return out          # stagger: the next fragment closes >= gap after the last close
        order = sorted(self.fragments)
        if (gap > 0.0 or max_closes > 0) and order:
            # round-robin: the scan starts after the fragment closed last, so a
            # fragment that is due again every slot cannot starve the others
            k = self._gap_cursor % len(order)
            order = order[k:] + order[:k]
        if urgent:
            # Prioritize staged handoff fragments first, then newly adopted fragments
            # awaiting their first post-takeover/move commit, ahead of steady-state closes.
            order = (
                [p for p in order if p in self._pending_removals]
                + [p for p in order if p in newly_adopted and p not in self._pending_removals]
                + [p for p in order if p in held_ready and p not in self._pending_removals and p not in newly_adopted]
                + [p for p in order if p not in urgent]
            )
        ready_to_close: list[tuple[int, CloseDecision, dict[int, float], bool]] = []
        for p in order:
            if getattr(self, "_handoff_yield", False) and p not in self._pending_removals:
                break
            if fragment_ids is not None and p not in fragment_ids:
                continue
            if gap_blocked and p not in urgent:
                continue
            st = self._states[p]
            if st.stopped or st.sealed or self._rounds[p] is None or p in self._inflight or not self._clocks[p].is_open:
                continue
            if p in self._pending_removals and p in self._handoff_cutover:
                # Relay already handed off fragment p to its new home; never silently
                # drop an open round carrying admitted offers without raising an alarm.
                rnd_p = self._rounds.get(p)
                if rnd_p is not None and rnd_p.admitted:
                    logger.error(
                        "fragment %d: relay cut over before handoff finished with %d admitted offers "
                        "(offers remain durably replicated on peers for adopting home)",
                        p, len(rnd_p.admitted),
                    )
                    self._alarm(f"handoff_cutover_with_open_offers:f{p}:n={len(rnd_p.admitted)}")
                self._rounds[p] = None
                self._clocks[p].abandon()
                self._handoff_cutover.discard(p)
                continue
            live = self._deadline_roster(p, now)
            handoff_fast_close = False
            if p in self._pending_removals and not self._router_fragment(p):
                clock = self._clocks[p]
                if clock.quorum_met() and len(self._heard) >= self._cohort_minimum(p):
                    handoff_fast_close = True
            decision: CloseDecision | None = None
            if handoff_fast_close:
                clock = self._clocks[p]
                decision = CloseDecision(
                    reason=CLOSE_EARLY,
                    owners=clock.owners,
                    cohort=clock.cohort,
                    grace_s=0.0,
                    waited_s=max(0.0, now - clock.opened_at),
                    period_s=clock.period_s,
                )
            elif float(getattr(self.loop_cfg, "fixed_round_clock_s", 0.0)) > 0.0:
                clock = self._clocks[p]
                rnd_p = self._rounds[p]
                cap_k = int(getattr(self.loop_cfg, "max_cohort_per_round", 0))
                fixed_s = float(getattr(self.loop_cfg, "fixed_round_clock_s", 0.0))
                admitted_n = len(rnd_p.admitted) if rnd_p is not None else 0
                standby_n = len(rnd_p.standby) if rnd_p is not None else 0
                _cov_m = int(rnd_p.cov_m) if rnd_p is not None else 0
                if _cov_m > 0:
                    standby_n -= len(rnd_p.unscheduled & set(rnd_p.standby))   # never merged: not available
                total_avail = admitted_n + standby_n
                min_c = self._cohort_minimum(p)
                if self._router_fragment(p):
                    _r_roster = self._router_quorum_roster(p, now)
                    if _cov_m > 1:
                        _r_roster_n = sum(
                            1 for n in _r_roster
                            if self._coverage_scheduled(p, int(rnd_p.version), int(n), _cov_m,
                                                        rnd_p.cov_salt, rnd_p.cov_started, rnd_p.cov_rot)
                        )
                    else:
                        _r_roster_n = len(_r_roster)
                    if cap_k > 0:
                        _r_roster_n = min(_r_roster_n, cap_k)
                    min_c = max(min_c, math.ceil(0.5 * _r_roster_n))
                waited = max(0.0, now - clock.opened_at)
                # A router round has no RDA lane, so the clock's RDA cohort count stays 0 and
                # quorum_met() can never hold for it: its quorum is the owner count, and its
                # cohort is the snapshot count checked against min_c below.
                quorum_ok = (
                    int(clock.owners) >= int(clock.quorum_owners)
                    if self._router_fragment(p) else clock.quorum_met()
                )
                if cap_k > 0 and admitted_n >= cap_k and quorum_ok and admitted_n >= min_c:
                    decision = CloseDecision(
                        reason=CLOSE_EARLY,
                        owners=clock.owners,
                        cohort=admitted_n,
                        grace_s=0.0,
                        waited_s=waited,
                        period_s=fixed_s,
                    )
                elif waited >= fixed_s and total_avail >= min_c and quorum_ok:
                    decision = CloseDecision(
                        reason=CLOSE_EARLY,
                        owners=clock.owners,
                        cohort=min(total_avail, cap_k) if cap_k > 0 else total_avail,
                        grace_s=0.0,
                        waited_s=waited,
                        period_s=fixed_s,
                    )
                elif waited >= max(fixed_s, float(clock.hard_s)):
                    decision = clock.poll(now, live=live)
                if decision is None:
                    continue
            else:
                if self.loop_cfg.deadline_participation or (self._live_rounds_active() and self.loop_cfg.learners_non_quorum):
                    clock = self._clocks[p]
                    nominal_s = float(clock.period_s)
                    if self._live_rounds_active():
                        live_all = self._live_roster(p, now)
                        active = set(live_all)
                        if clock.sent and clock.reported_p50(now) is not None:
                            h_step = float(clock.H) * float(clock.step_ema)
                            nominal_s = min(
                                float(clock.period_s),
                                h_step + min(float(clock.close_margin_s), max(2.0, h_step)),
                            )
                            clock.period_s = min(float(clock.period_s), nominal_s)
                            clock.hard_s = min(float(clock.hard_s), clock.period_s)
                    elif (
                        self.loop_cfg.auto_learners
                        and os.environ.get("MESH_SCALE_TRUNK_LIVE_CLOSE", "1").strip().lower() not in {"0", "false", "no", "off"}
                    ):
                        active = set(live)
                    else:
                        active = (set(self.roster) - self._live_seed_exclude) | set(self._heard)
                    missing = active - clock.sent
                    if missing and now < clock.opened_at + nominal_s:
                        continue
                if self._router_fragment(p):
                    clock = self._clocks[p]
                    if now < clock.opened_at + clock.hard_close_s(self._router_quorum_roster(p, now)):
                        continue
                decision = self._clocks[p].poll(now, live=live)
                if decision is None:
                    continue
                if decision.reason == CLOSE_EARLY and len(self._heard) < self._cohort_minimum(p):
                    continue        # hard close only until min_cohort distinct members were heard on this home
            if not handoff_fast_close and self._quorum_hold(p, decision, now):
                continue            # sealed quorum_hold_s: cohort met, owner quorum not yet; wait a bounded time
            if bool(getattr(self.loop_cfg, "parallel_fragment_close", False)) and gap <= 0.0 and max_closes <= 0:
                ready_to_close.append((p, decision, live, handoff_fast_close))
                continue
            rec = self._close_round(p, decision, now, live)
            if rec is not None:
                if hasattr(self, "_newly_adopted"):
                    self._newly_adopted.discard(p)
                out.append(rec)
                self._last_close_at = now
                if (gap > 0.0 and not handoff_fast_close) or (max_closes > 0 and len(out) >= max_closes):
                    self._gap_cursor = sorted(self.fragments).index(p) + 1
                    break       # one close per gap or per lock-narrowed tick, in fragment order
        if ready_to_close:
            def _guarded_close(fp, dec, lv):
                # One fragment's failure must not take the others' results with it, and the
                # fragment itself is put back on its feet by the next tick (_reopen_orphans).
                try:
                    return self._close_round(fp, dec, now, lv)
                except Exception:  # noqa: BLE001
                    logger.exception("fragment %d: close failed", fp)
                    self._count("trunk_close_failed")
                    self._alarm(f"close_failed:f{fp}@v{self._states[fp].version}")
                    return None

            if len(ready_to_close) == 1:
                p, decision, live, _hfc = ready_to_close[0]
                rec = _guarded_close(p, decision, live)
                if rec is not None:
                    if hasattr(self, "_newly_adopted"):
                        self._newly_adopted.discard(p)
                    out.append(rec)
                    self._last_close_at = now
            else:
                from concurrent.futures import ThreadPoolExecutor
                workers = int(self.loop_cfg.close_workers) or min(4, len(ready_to_close))
                workers = max(1, min(workers, len(ready_to_close)))

                def _run_close(item):
                    fp, dec, lv, _hfc = item
                    return fp, _guarded_close(fp, dec, lv)

                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trunk-close") as pool:
                    for fp, rec in pool.map(_run_close, ready_to_close):
                        if rec is not None:
                            if hasattr(self, "_newly_adopted"):
                                self._newly_adopted.discard(fp)
                            out.append(rec)
                            self._last_close_at = now
        return out

    def _quorum_hold_ready(self, p: int) -> bool:
        """True when fragment ``p``'s open round was held for its owner quorum and has it now."""
        held = self._quorum_held.get(int(p))
        clock = self._clocks.get(int(p))
        rnd = self._rounds.get(int(p))
        if held is None or clock is None or rnd is None or not clock.is_open or int(rnd.version) != int(held[0]):
            return False
        return int(clock.owners) >= int(self._frag_quorum.get(int(p), 0))

    def _quorum_hold(self, p: int, decision: CloseDecision, now: float) -> bool:
        """Sealed ``quorum_hold_s``: should the round of fragment ``p``, which the clock says must
        close now, stay open a little longer for its owner quorum?

        Only a close on the clock (never an early close) of a non-router round whose cohort is met
        (at least ``min_cohort`` admitted nonzero RDA offers) and whose admitted owner offers are
        below the quorum is held, and only until ``quorum_hold_s`` after the moment it first should
        have closed. The round stays what it was: offers for its version are admitted as before, and
        the first tick after the owner quorum is admitted closes it. When the hold runs out the
        round closes exactly as it would have without the key (a quorum NOOP)."""
        hold_s = float(getattr(self.loop_cfg, "quorum_hold_s", 0.0) or 0.0)
        p = int(p)
        if hold_s <= 0.0:
            return False
        rnd = self._rounds.get(p)
        clock = self._clocks[p]
        if rnd is None or decision.reason == CLOSE_EARLY or self._router_fragment(p) or p in self._pending_removals:
            return False
        need = int(self._frag_quorum.get(p, 0))
        if need <= 0 or int(clock.owners) >= need:
            return False
        if int(clock.cohort) < int(self._cohort_minimum(p)):
            return False            # nothing admitted that an owner offer could turn into an update
        held = self._quorum_held.get(p)
        if held is None or int(held[0]) != int(rnd.version):
            held = self._quorum_held[p] = (int(rnd.version), float(now))
            self._count("trunk_quorum_hold")
            logger.info("fragment %d v%d: hard close reached with cohort %d and %d of %d owner offers; "
                        "holding the round open for at most %.1f s", p, int(rnd.version), int(clock.cohort),
                        int(clock.owners), need, hold_s)
        if float(now) - float(held[1]) >= hold_s:
            self._count("trunk_quorum_hold_expired")
            logger.info("fragment %d v%d: owner quorum hold ran out after %.1f s", p, int(rnd.version),
                        float(now) - float(held[1]))
            return False
        return True

    def _paged_ingest_active(self) -> bool:
        raw = os.environ.get("MESH_TRUNK_PAGED_INGEST", "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        if self.loop_cfg.paged_ingest:
            return True
        if self.loop_cfg.auto_learners and _ingest_max_pages() > 1:
            return True
        return False

    def _prefetch_decode_page(self, p: int, items: Sequence[tuple[int, Envelope, Mapping[tuple[str, str], bytes]]],
                              auth_verdicts: dict | None = None) -> dict[str, dict[str, tuple[Any, Any]]]:
        """Parallel hash-verify and CSRC decode for a batch of envelopes when
        ``intake_decode_workers > 1`` and ``fold_at_intake`` is active.

        Nothing is hashed or decoded for a sender ``intake`` would refuse before looking at the
        payload: the fragment's state, membership, intake's identity pre-check (run epoch, term,
        incarnation, slot, exact resend, bounds), the admission tracker and the offer
        authentication hook are checked first, here, in order and on one thread. The hook's verdict is handed to ``intake`` through ``auth_verdicts`` (keyed by
        the envelope object) so it runs once per offer."""
        workers = min(6, int(self.loop_cfg.intake_decode_workers))
        rnd = self._rounds.get(p)
        st = self._states.get(p)
        view = self.views.get(p, {})
        if (
            self.loop_cfg.streaming_intake_decode
            or workers <= 1
            or len(items) < 4
            or rnd is None
            or rnd.accumulator is None
            or st is None
            or self._router_fragment(p)
            or self.stats_fn is not csrc_lane_stats
        ):
            return {}
        from mesh.runtime.trunk_syncer.merge import PacketBinding, decode_class_packet
        produced_v = int(st.version) + 1
        debt_on = bool(self._frag_cfg[p].debt_lane)

        def _decode_one(item):
            _seq, env, pkts = item
            if int(env.version) != int(st.version) or int(env.fragment_id) != p:
                return None
            out_lanes: dict[str, tuple[Any, Any]] = {}
            for lane in env.lanes:
                v_cls = view.get(lane.cls)
                if v_cls is None:
                    return None
                fb = pkts.get((lane.cls, LANE_FRESH))
                db = pkts.get((lane.cls, LANE_DEBT))
                if fb is None or len(fb) != lane.fresh_bytes or cid_of(fb) != lane.fresh_cid:
                    return None
                if lane.has_debt:
                    if db is None or len(db) != lane.debt_bytes or cid_of(db) != lane.debt_cid:
                        return None
                elif db:
                    return None
                try:
                    f_vec = decode_class_packet(
                        bytes(fb), v_cls, cls_name=lane.cls,
                        binding=PacketBinding(p, produced_v, int(env.node_id), LANE_FRESH, str(lane.fresh_cid)),
                    )
                    d_vec = (
                        decode_class_packet(
                            bytes(db), v_cls, cls_name=lane.cls,
                            binding=PacketBinding(p, produced_v, int(env.node_id), LANE_DEBT, str(lane.debt_cid)),
                        )
                        if (db and debt_on)
                        else None
                    )
                except Exception:
                    return None
                out_lanes[lane.cls] = (f_vec, d_vec)
            return env.offer_id, out_lanes

        eligible = []
        if not (st.sealed or st.stopped or self.lease is None or self.lease_lost):
            offer_guard = getattr(self, "offer_auth_guard", None)
            tracker = self.roster_tracker if self.loop_cfg.dynamic_roster else None
            for item in items:
                _seq, env, pkts = item
                if int(env.version) != int(st.version) or int(env.fragment_id) != p or not pkts:
                    continue
                if int(env.node_id) not in self.roster:
                    continue        # a new sender is decoded inside intake, after it has been admitted
                oid = env.offer_id
                if oid in rnd.admitted or oid in rnd.standby:
                    continue
                # intake's own identity pre-check (run epoch, term, member, incarnation, weight,
                # version, slot, exact resend, step and token bounds) on stubbed statistics: reads only
                if not self._admit(env, st, {lane.cls: _PASS for lane in env.lanes}).ok:
                    continue
                if tracker is not None and tracker.check_offer_admission(int(env.node_id), int(env.incarnation)) is not None:
                    continue
                if callable(offer_guard):
                    verdict = offer_guard(env, pkts)
                    if auth_verdicts is not None:
                        auth_verdicts[id(env)] = verdict
                    if verdict:
                        continue
                eligible.append(item)
        if len(eligible) < 2:
            return {}
        from mesh.runtime import threads as _mesh_threads
        result: dict[str, dict[str, tuple[Any, Any]]] = {}
        with _mesh_threads.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trunk-intake-decode") as pool:
            for res in pool.map(_decode_one, eligible):
                if res is not None:
                    result[res[0]] = res[1]
        return result

    def _ingest(self, now: float) -> None:
        started = time.monotonic()
        if not self._paged_ingest_active():
            frags_in = [p for p in self.fragments if p not in self._handoff_cutover]
            if not frags_in:
                self.metrics["trunk_ingest_s"] = time.monotonic() - started
                return
            pull_pages = getattr(self.transport, "pull_envelope_pages", None)
            pages = (pull_pages({p: self._frag_seq[p] for p in frags_in}) if callable(pull_pages)
                     else ((p, self.transport.pull_envelopes([p], self._frag_seq[p])) for p in frags_in))
            try:
                for p, items in pages:
                    apply_started = time.monotonic()
                    for seq, env, packets in sorted(items, key=lambda it: int(it[0])):
                        self._frag_seq[p] = max(self._frag_seq[p], int(seq))
                        self.intake(env, packets, now)
                    self.metrics[f"fragment.{p}.intake_apply_s"] = time.monotonic() - apply_started
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if "not_home" in msg and self._pending_removals:
                    for dp in list(self._pending_removals):
                        if f"not_home:{dp}:" in msg or msg.endswith(f"not_home:{dp}"):
                            self._handoff_cutover.add(dp)
                            logger.info("fragment %d: relay already cut over (not_home); completing boundary handoff", dp)
                else:
                    raise
            finally:
                if hasattr(pages, "close"):
                    pages.close()
                self.metrics["trunk_ingest_s"] = time.monotonic() - started
            return

        # Paged ingest drain loop with per-tick back-pressure caps (closes limit 7.3).
        lc = self.loop_cfg
        max_pages = int(lc.ingest_max_pages) if lc.paged_ingest else _ingest_max_pages()
        max_envs = int(lc.ingest_max_envelopes)
        max_bytes = int(lc.ingest_max_bytes)
        time_budget = float(lc.ingest_time_budget_s)
        total_envs = 0
        total_bytes = 0
        total_pages = 0
        backpressured = False
        pull_pages = getattr(self.transport, "pull_envelope_pages", None)
        active_frags = [p for p in self.fragments if p not in self._handoff_cutover]
        pages_per_frag = {p: 0 for p in active_frags}

        while active_frags:
            if total_envs >= max_envs or total_bytes >= max_bytes or (time_budget > 0.0 and (time.monotonic() - started) >= time_budget):
                backpressured = True
                break
            cursors = {p: self._frag_seq[p] for p in active_frags}
            pages = (pull_pages(cursors) if callable(pull_pages)
                     else ((p, self.transport.pull_envelopes([p], cursors[p])) for p in active_frags))
            next_active: list[int] = []
            not_home_retry = False
            try:
                for p, items in pages:
                    pages_per_frag[p] += 1
                    total_pages += 1
                    if not items:
                        continue
                    apply_started = time.monotonic()
                    ordered = sorted(items, key=lambda it: int(it[0]))
                    auth_verdicts: dict = {}
                    predecoded = self._prefetch_decode_page(p, ordered, auth_verdicts)
                    frag_advanced = False
                    for seq, env, packets in ordered:
                        iseq = int(seq)
                        if iseq > self._frag_seq[p]:
                            self._frag_seq[p] = iseq
                            frag_advanced = True
                        if not packets and bool(getattr(self.transport, "live_pull", False)):
                            # skip_stale_pull: the relay withheld the payload because the envelope's version
                            # is below the fragment's committed head. Same outcome as the refusal it would
                            # have met here (stale_version, in no record), without the bytes; a member that
                            # is still sending stays live.
                            self._count("trunk_refused")
                            self._count(f"trunk_refused:{REASON_STALE_VERSION}")
                            self._count("trunk_stale_payload_skipped")
                            _said_hooks.home_offer_refused(self, env, REASON_STALE_VERSION, place="trunk_offer_withheld")
                            try:
                                self._note_withheld_live(env, p, now)
                            except Exception:  # noqa: BLE001 - liveness bookkeeping must not stop the ingest
                                pass
                            total_envs += 1
                            continue
                        self.intake(env, packets, now, predecoded=predecoded.get(env.offer_id),
                                    auth_verdict=auth_verdicts.get(id(env), _AUTH_NOT_CHECKED))
                        total_envs += 1
                        total_bytes += sum(len(b) for b in packets.values())
                    self.metrics[f"fragment.{p}.intake_apply_s"] = time.monotonic() - apply_started
                    if frag_advanced:
                        if pages_per_frag[p] < max_pages:
                            next_active.append(p)
                        else:
                            backpressured = True
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if "not_home" in msg and self._pending_removals:
                    marked = False
                    for dp in list(self._pending_removals):
                        if f"not_home:{dp}:" in msg or msg.endswith(f"not_home:{dp}"):
                            self._handoff_cutover.add(dp)
                            marked = True
                            logger.info("fragment %d: relay already cut over (not_home); completing boundary handoff", dp)
                    if not marked:
                        for dp in list(self._pending_removals):
                            self._handoff_cutover.add(dp)
                    next_active = [p for p in active_frags if p not in self._handoff_cutover]
                    not_home_retry = bool(next_active)
                else:
                    raise
            finally:
                if hasattr(pages, "close"):
                    pages.close()
            if not_home_retry:
                active_frags = next_active
                continue
            active_frags = next_active

        if backpressured:
            self._count("trunk_ingest_backpressure")
        self._count("trunk_ingest_pages", total_pages)
        self.metrics["trunk_ingest_last_envelopes"] = float(total_envs)
        self.metrics["trunk_ingest_last_bytes"] = float(total_bytes)
        self.metrics["trunk_ingest_s"] = time.monotonic() - started

    # -- liveness (review round 3) ---------------------------------------------

    def _note_live(self, env: Envelope, rnd: _Round | None, now: float) -> None:
        """An envelope from a live member (identity verified): its reported
        step_s feeds the liveness table and the fragment clock; an envelope
        for the OPEN version marks the member as having sent; a NEWER
        incarnation supersedes the roster entry."""
        node = int(env.node_id)
        self._bump_incarnation(node, int(env.incarnation))
        p = int(env.fragment_id)
        key = f'{node}:{env.incarnation}'
        generation = env.fragment_generation
        if generation > self._generations[p].get(key, 0):
            self._generations[p][key] = generation
            if self._router_fragment(p):
                # Router captures bump the generation every boundary: not a new
                # lane epoch, no deadline-eligibility change (no revoke), and the
                # eviction of the node's older snapshot waits until this packet
                # has validated (intake, before admission).
                pass
            else:
                state = self._participation.get((p, node))
                if state is not None:
                    state.revoke()
                    state.generation = generation
                if rnd is not None:
                    for oid, offer in list(rnd.admitted.items()):
                        old = offer.env
                        if old.node_id == node and old.incarnation == env.incarnation and old.fragment_generation < generation:
                            del rnd.admitted[oid]
                            rnd.rejected[(node, old.incarnation, oid)] = (old, 'stale_generation')
                            if rnd.accumulator is not None:
                                rnd.accumulator.drop_offer(oid)
                            self._clocks[p].note_evicted(owner=offer.owner, in_cohort=lane_is_nonzero(offer.stats.get(CLS_RDA)))
                            self._count('trunk_evicted:stale_generation')
                    _inc_g = int(env.incarnation)
                    self._drop_standby(
                        rnd, lambda e: int(e.node_id) == node and int(e.incarnation) == _inc_g
                        and int(e.fragment_generation) < int(generation), 'stale_generation')
                self._count('trunk_fragment_generation_bump')
        if env.pacing:
            prev = self._pacing_reports.get(node)
            if prev is None or env.incarnation > prev[0] or (env.incarnation == prev[0] and env.pacing[6] > prev[1][6]):
                self._pacing_reports[node] = (env.incarnation, env.pacing, now, float(env.step_s))
        self._live[node] = (float(env.step_s), now)
        self._heard.add(node)
        if node in self._transition_until:
            # Its envelope ends the transition on every fragment clock.
            self._transition_until.pop(node, None)
            self._count("trunk_transition_ended")
        clock = self._clocks[int(env.fragment_id)]
        clock.note_report(node, float(env.step_s), now)
        if rnd is not None and int(env.version) == rnd.version:
            clock.note_sent(node, now)

    def _drop_standby(self, rnd: _Round, pred: Callable[[Envelope], bool], reason: str) -> int:
        """Offers waiting in a round's standby list (cohort cap overflow, or outside the coverage
        schedule) are subject to every eviction that applies to admitted offers: revocation, a
        newer incarnation, a newer fragment generation. A matching entry leaves the list as an
        explicit ``rejected:<reason>`` row and can no longer be promoted at the close. It was
        never counted on the round's clock, so the clock is not told."""
        dropped = 0
        for oid, offer in list(rnd.standby.items()):
            if not pred(offer.env):
                continue
            del rnd.standby[oid]
            rnd.unscheduled.discard(oid)
            if rnd.accumulator is not None:
                rnd.accumulator.drop_offer(oid)
            rnd.rejected[(int(offer.env.node_id), int(offer.env.incarnation), oid)] = (offer.env, str(reason))
            self._count(f"trunk_standby_evicted:{reason}")
            dropped += 1
        return dropped

    def _note_withheld_live(self, env: Envelope, p: int, now: float) -> bool:
        """A payload-withheld envelope (skip_stale_pull) is an UNAUTHENTICATED header: the learner's
        signature covers the packet bytes the relay did not send, and none of intake's checks
        (offer authentication, run epoch, term, incarnation) ran. Nothing it claims is recorded:
        no incarnation or generation bump, no step time, no pacing report, no clock report, no end
        of a transition. Only when the header agrees with what this home already holds for the
        member (this run epoch, a term not ahead of ours, exactly the roster's incarnation, a
        generation not below the known one, a version below the committed head) AND this home has
        already authenticated an offer of that member (it is in ``_heard`` with a last-heard time)
        is the member's last-heard time refreshed, with the step time it reported in its last
        AUTHENTICATED offer. The set of members heard on this home is never changed here.
        A relay can therefore at most keep a member this home already knows looking alive (it is
        trusted for availability); it cannot make an absent roster member count, lock a learner
        out, or change what the home believes about it."""
        node = int(env.node_id)
        member = self.roster.get(node)
        st = self._states.get(int(p))
        ok = (
            member is not None and st is not None
            and int(env.fragment_id) == int(p)
            and int(env.run_epoch) == int(self.run_epoch)
            and 0 <= int(env.term) <= int(self.term)
            and int(env.incarnation) == int(member.incarnation)
            and int(env.version) < int(st.version)
            and int(env.fragment_generation) >= int(self._generations[int(p)].get(f"{node}:{int(env.incarnation)}", 0))
        )
        if not ok:
            self._count("trunk_stale_payload_header_ignored")
            return False
        prev = self._live.get(node)
        if node not in self._heard or prev is None:
            # This home never authenticated an offer of this member: the header is the relay's word
            # and nothing else. It adds nobody to the members heard here and makes nobody live (an
            # invented live member is waited for before an early close and is counted in the record
            # this home signs).
            self._count("trunk_stale_payload_header_unheard")
            return False
        self._live[node] = (float(prev[0]), now)
        return True

    def _bump_incarnation(self, node: int, incarnation: int) -> bool:
        """The roster's current incarnation of a node is the newest seen in a
        valid envelope of this run (or the relay roster's, if larger). On a
        bump, the older incarnation's admitted envelopes leave every open
        round as rejected:stale_incarnation (full re-credit semantics; the
        dead incarnation ignores the row anyway)."""
        member = self.roster.get(int(node))
        if member is None or int(incarnation) <= int(member.incarnation):
            return False
        if self.loop_cfg.small_fleet_cohort:
            self._cohort_bumped.add((int(node), int(incarnation)))
        self.roster[int(node)] = Member(incarnation=int(incarnation), weight=float(member.weight), owner=bool(member.owner))
        for p in self.fragments:
            state = self._participation.get((p, int(node)))
            if state is not None:
                if state.incarnation != incarnation:
                    state.revoke()
                state.incarnation = incarnation
        self._count("trunk_incarnation_bump")
        for p, rnd in self._rounds.items():
            if rnd is None:
                continue
            for offer_id, a in list(rnd.admitted.items()):
                if int(a.env.node_id) == int(node) and int(a.env.incarnation) < int(incarnation):
                    del rnd.admitted[offer_id]
                    rnd.rejected[(int(node), int(a.env.incarnation), offer_id)] = (a.env, "stale_incarnation")
                    if rnd.accumulator is not None:
                        rnd.accumulator.drop_offer(offer_id)
                    self._clocks[p].note_evicted(owner=a.owner, in_cohort=lane_is_nonzero(a.stats.get(CLS_RDA)))
                    self._count("trunk_evicted:stale_incarnation")
            self._drop_standby(
                rnd, lambda e: int(e.node_id) == int(node) and int(e.incarnation) < int(incarnation), "stale_incarnation")
        return True

    def update_roster(self, roster: Mapping[int, Member], *, roster_epoch: int | None = None,
                      throughput: Mapping[int, ThroughputClass] | None = None,
                      live_seed_exclude: Iterable[int] | None = None, replace: bool = False) -> float:
        """Relay roster report (a roster epoch): new members join; a larger
        incarnation supersedes (never a smaller one); weights/roles follow
        the report; W_full is recomputed for every fragment's controller
        state. Returns the new W_full."""
        if replace:
            present = {int(n) for n in roster}
            for node in set(self.roster) - present:
                self.evict_node(node)
            # Already-admitted work stays in the open round. New arrivals
            # fail membership; the next round takes the new denominator.
        if live_seed_exclude is not None:
            # spare join slots follow the reload (a spare that became a real
            # member is seeded; a new spare is not)
            self._live_seed_exclude = frozenset(int(n) for n in live_seed_exclude)
        for node, member in dict(roster).items():
            member = member if isinstance(member, Member) else Member(**dict(member))
            cur = self.roster.get(int(node))
            if cur is None:
                self.roster[int(node)] = member
                if self.loop_cfg.live_seed_roster and self._started and int(node) not in self._live_seed_exclude:
                    self._live.setdefault(int(node), (0.0, self._now(None)))
                continue
            self.roster[int(node)] = Member(incarnation=cur.incarnation, weight=float(member.weight), owner=bool(member.owner))
            self._bump_incarnation(int(node), int(member.incarnation))
        if throughput is not None:
            from dataclasses import replace as dc_replace
            for key, capacity in throughput.items():
                node = int(key)
                previous = self.throughput.get(node)
                if node in self._nominal_declarations and previous is not None:
                    capacity = dc_replace(capacity, nominal_tokens_per_step=previous.nominal_tokens_per_step)
                self.throughput[node] = capacity
        if roster_epoch is not None:
            self.roster_epoch = int(roster_epoch)
        w = self._refresh_w_full()
        # Zero-learner start & live ownership-epoch promotion:
        # 1) An open round seeded with w_full == 0 takes the newly joined mass.
        # 2) If update_roster promoted an already-admitted node to owner=True
        #    (e.g., signed ownership-epoch arrived after v0 offers), recount
        #    clock.owners so quorum_met() reflects the live owner set immediately.
        now_u = self._now(None)
        for p in self.fragments:
            rnd = self._rounds.get(p)
            if rnd is None:
                continue
            if float(self._round_w_full.get(p, 0.0)) <= 0.0:
                self._round_w_full[p] = self._frag_w_full[p]
            clk = self._clocks.get(p)
            if clk is not None and clk.is_open and rnd.admitted:
                new_owners = 0
                for a in rnd.admitted.values():
                    m = self.roster.get(int(a.env.node_id))
                    is_own = bool(m.owner) if m is not None else False
                    a.owner = is_own
                    if is_own:
                        new_owners += 1
                if new_owners != clk.owners:
                    clk.owners = new_owners
                    if clk.cohort_met_at is None and clk.quorum_met():
                        clk.cohort_met_at = now_u
                    elif not clk.quorum_met():
                        clk.cohort_met_at = None
        return w

    def evict_node(self, node: int) -> dict:
        """Forget every per-node scheduling row of a departed box: roster and
        throughput class, nominal declaration, liveness, deadline participation
        (every fragment), late streaks, heard/silent membership and the seen
        ledger's slots (its offer ids stay seen: an exact resend is still a
        duplicate). Already-admitted work in an open round stays -- it is
        committed evidence, not a queue. Idempotent; returns the counts. Used
        by ``update_roster(replace=True)`` and by the operator eviction path
        (ops/fleet/fleet_assignment.py evict/purge) which also drops the
        box's held offers at the trunk home (store.trunk_env_drop_node)."""
        node = int(node)
        counts = {"roster": 0, "throughput": 0, "nominal": 0, "live": 0, "participation": 0,
                  "late_streak": 0, "heard": 0, "silent": 0, "seen_slots": 0}
        if self.roster.pop(node, None) is not None:
            counts["roster"] = 1
        if self.throughput.pop(node, None) is not None:
            counts["throughput"] = 1
        if self._nominal_declarations.pop(node, None) is not None:
            counts["nominal"] = 1
        if self._live.pop(node, None) is not None:
            counts["live"] = 1
        for p in self.fragments:
            if self._participation.pop((p, node), None) is not None:
                counts["participation"] += 1
            if self._late_streak.pop((node, p), None) is not None:
                counts["late_streak"] += 1
        if node in self._heard:
            self._heard.discard(node)
            counts["heard"] = 1
        if node in self._silent:
            self._silent.discard(node)
            counts["silent"] = 1
        auto = getattr(self, "_auto_learners", None)
        if auto is not None:
            auto.discard(node)
        if getattr(self, "_cohort_first_heard", None) is not None and self.loop_cfg.small_fleet_cohort:
            self._cohort_first_heard = {key: at for key, at in self._cohort_first_heard.items() if key[0] != node}
            self._cohort_bumped = {key for key in self._cohort_bumped if key[0] != node}
            self._cohort_silent_returned = {key for key in self._cohort_silent_returned if key[0] != node}
        before = len(self._seen.slots)
        self._seen.slots = {s for s in self._seen.slots if int(s[0]) != node}
        counts["seen_slots"] = before - len(self._seen.slots)
        # Every other table keyed by node: on a public fleet identities come and go without end,
        # and a row kept for each one that ever sent an offer is unbounded memory (and, for the
        # generation table, unbounded checkpoint meta). A node that returns is a new admission:
        # its incarnation, generation and pacing are learned again from its first offer; replay of
        # its old offers stays refused by version and by the seen offer ids. (The returned counts
        # keep their shape; these rows are counted in the metric only.)
        rows = 0
        for name in ("_pacing_reports", "_cov_added_at", "_transition_until"):
            table = getattr(self, name, None)
            if isinstance(table, dict):
                rows += table.pop(node, None) is not None
        prefix = f"{node}:"
        for gens in (getattr(self, "_generations", None) or {}).values():
            stale = [k for k in gens if str(k).startswith(prefix)]
            for k in stale:
                del gens[k]
            rows += len(stale)
        for lmap in (getattr(self, "_last_merged_version", None) or {}).values():
            rows += lmap.pop(node, None) is not None
        for clock in (getattr(self, "_clocks", None) or {}).values():
            for name in ("_reported", "_cadence", "_node_last", "last_send", "_excused"):
                table = getattr(clock, name, None)
                if isinstance(table, dict):
                    rows += table.pop(node, None) is not None
        if rows:
            self._count("trunk_node_rows_forgotten")
        if any(counts.values()):
            self._count("trunk_node_evicted")
        return counts

    def revoke_node(self, node: int, *, min_incarnation: int = 1, reason: str = "revoked") -> dict:
        """Fail-closed revocation: drop already-admitted offers from ``node`` at
        ``incarnation >= min_incarnation`` out of EVERY open round BEFORE merge
        (marking streaming accumulators for rebuild), and evict the node from
        the roster if its active incarnation is revoked."""
        node = int(node)
        min_inc = int(min_incarnation)
        dropped = 0
        for p in self.fragments:
            rnd = self._rounds.get(p)
            if rnd is None:
                continue
            to_drop = [
                (oid, offer)
                for oid, offer in list(rnd.admitted.items())
                if int(offer.env.node_id) == node and int(offer.env.incarnation) >= min_inc
            ]
            for oid, offer in to_drop:
                del rnd.admitted[oid]
                if rnd.accumulator is not None:
                    rnd.accumulator.drop_offer(oid)
                rnd.rejected[(node, int(offer.env.incarnation), oid)] = (offer.env, str(reason))
                self._clocks[p].note_evicted(
                    owner=bool(offer.owner),
                    in_cohort=lane_is_nonzero(offer.stats.get(CLS_RDA)),
                )
                dropped += 1
                self._count(f"trunk_evicted:{reason}")
            # offers still waiting for a place in the cohort are revoked with the admitted ones
            dropped += self._drop_standby(
                rnd, lambda e: int(e.node_id) == node and int(e.incarnation) >= min_inc, str(reason))
        evicted_counts: dict[str, int] = {}
        cur = self.roster.get(node)
        if cur is not None and int(cur.incarnation) >= min_inc:
            evicted_counts = self.evict_node(node)
        return {"open_offers_dropped": dropped, "evicted": evicted_counts}

    def _learner_role_weight(self, p: int, member: Member) -> float:
        """The role weight admission folds into w_i: owners keep their roster
        weight; learners take the fragment's ACTIVE learner weight (a
        reconfigured learner_weight flips per fragment at its boundary, so
        an open round keeps the weights it was admitted under)."""
        if bool(member.owner):
            return float(member.weight)
        return float(self._frag_learner_weight[p])

    def _refresh_w_full(self, fragment_id: int | None = None) -> float:
        """W_full per fragment = potential weight of the roster at nominal
        throughput (section 4.1; `merge.w_full_from_roster`) under the
        fragment's active learner weight, pinned into its ControllerState.
        0 (mass = 1, CONTROL) when S1b is absent."""
        try:
            from mesh.runtime.trunk_syncer.merge import w_full_from_roster
        except ImportError:  # pragma: no cover - S1b absent
            return 0.0
        lc = self.loop_cfg
        roster_view = {
            n: (m if m.owner else Member(incarnation=m.incarnation, weight=1.0, owner=False))
            for n, m in self.roster.items()
        }
        targets = self.fragments if fragment_id is None else (int(fragment_id),)
        for p in targets:
            w = float(w_full_from_roster(
                roster_view, self.throughput, H=lc.H, quality_exp=lc.weight_quality_exp,
                learner_weight=self._frag_learner_weight[p],
            ))
            self._frag_w_full[p] = w
            if self.loop_cfg.ownerless_open_admission and self._round_w_full.get(p, 0.0) <= 0.0 and w > 0.0:
                self._round_w_full[p] = w
            st = self._states[p]
            if st.ctl is not None and hasattr(st.ctl, "w_full"):
                with st.lock:
                    st.ctl.w_full = w
        self.w_full = self._frag_w_full[self.fragments[0]] if self.fragments else 0.0
        return self.w_full

    def _fold_at_intake_active(self) -> bool:
        if os.environ.get("MESH_TRUNK_FOLD_AT_INTAKE", "").strip().lower() in ("0", "false", "no", "off"):
            return False
        return bool(self.loop_cfg.fold_at_intake)

    def _compact_record_stats_active(self) -> bool:
        raw = os.environ.get("MESH_TRUNK_COMPACT_RECORD_STATS", "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        if self.loop_cfg.compact_record_stats:
            return True
        if self.loop_cfg.auto_learners and _compact_record_stats_enabled(len(self.roster)):
            return True
        return False

    def _live_rounds_active(self) -> bool:
        if os.environ.get("MESH_TRUNK_LIVE_ROSTER_ROUNDS", "").strip().lower() in ("0", "false", "no", "off"):
            return False
        return bool(self.loop_cfg.live_roster_rounds)

    def _live_w_full_for_round(self, p: int, now: float, admitted: Sequence[_Admitted]) -> float:
        """Compute W_full from live learners actually present (plus admitted cohort),
        so departed learners never depress update mass (limit 7.9)."""
        try:
            from mesh.runtime.trunk_syncer.merge import w_full_from_roster
        except ImportError:
            return float(self._round_w_full.get(p, self.w_full))
        present = set(self._live_roster(p, now)) | {int(a.env.node_id) for a in admitted}
        roster_view = {}
        for n in present:
            m = self.roster.get(n)
            if m is None:
                continue
            roster_view[n] = m if m.owner else Member(incarnation=m.incarnation, weight=1.0, owner=False)
        if not roster_view:
            return float(self._round_w_full.get(p, self.w_full))
        lc = self.loop_cfg
        w = float(
            w_full_from_roster(
                roster_view,
                self.throughput,
                H=lc.H,
                quality_exp=lc.weight_quality_exp,
                learner_weight=self._frag_learner_weight[p],
            )
        )
        return w if w > 0.0 else float(self._round_w_full.get(p, self.w_full))

    def _cohort_minimum(self, p: int) -> int:
        if self.loop_cfg.small_fleet_cohort:
            return self._round_min_cohort[p]
        return self._frag_min_cohort[p]

    def _live_roster(self, p: int, now: float) -> dict[int, float]:
        """Live roster members -> reported step_s (0 = unreported): members
        heard from within the fragment clock's horizon on ANY home fragment
        (robust to a box that skipped a boundary of this one)."""
        horizon = self._clocks[p].horizon_s()
        return {n: s for n, (s, t) in self._live.items()
                if n in self.roster and now - t <= horizon and not self._transition_excused(n, now)}

    def _router_quorum_roster(self, p: int, now: float) -> dict[int, float]:
        """Members counted toward router_avg quorum and deadline.

        When ``learners_non_quorum=True`` (two-tier mode), non-owning learners
        contribute opportunistically and never enter router quorum or deadlines.
        """
        live = self._live_roster(p, now)
        if not self.loop_cfg.learners_non_quorum:
            return live
        return {n: s for n, s in live.items() if n in self.roster and self.roster[n].owner}

    def _deadline_roster(self, p: int, now: float) -> dict[int, float]:
        """Members entitled to extend this fragment's wait; all may still submit.

        Required owner/cohort thresholds remain in RoundClock and _close_round.
        A suspended owner cannot be counted toward quorum without an offer.
        """
        live = self._live_roster(p, now)
        if self.loop_cfg.learners_non_quorum:
            live = {n: s for n, s in live.items() if n in self.roster and self.roster[n].owner}
        if not self.loop_cfg.deadline_participation:
            return live
        return {n: s for n, s in live.items()
                if (p, n) in self._participation and self._participation[p, n].eligible}

    def published_step_s_p50(self, fragment_id: int, now: float | None = None) -> float:
        """The step time the boxes align their accumulation to: the fixed
        `step_s_target` when configured, else the measured fleet p50."""
        target = float(self.loop_cfg.step_s_target)
        if self.loop_cfg.pacing_capacity:
            target, _ = self._capacity_policy(self._now(now))
            return float(target or 0.0)
        return target if target > 0.0 else self.step_s_p50(fragment_id, now)

    def _capacity_policy(self, now: float) -> tuple[float | None, float | None]:
        from .pacing import CapacityReport, cohort_capacity_target
        reports, progress = [], []
        for node, (inc, row, heard, step_s) in self._pacing_reports.items():
            member = self.roster.get(node)
            if member is None or member.incarnation != inc:
                continue
            age = max(0.0, now-heard)
            reports.append(CapacityReport(row[0], row[1], int(row[2]), age_s=age,
                samples=int(row[3]), eligible=bool(row[4])))
            if row[4] and age <= 1800 and row[3] >= 4 and step_s > 0:
                progress.append(row[5] + age/step_s)
        proposed = cohort_capacity_target(reports,
            reference_accum=self.loop_cfg.pacing_reference_accum, max_age_s=1800,
            quantile=self.loop_cfg.pacing_quantile)
        if proposed is not None:
            if self._pacing_target is None:
                self._pacing_target = proposed
            elif self._pacing_target_at is not None:
                # Limit motion per elapsed minute, independent of fragment count.
                frac = min(0.05, max(0.0, now-self._pacing_target_at)/60*0.05)
                delta = self._pacing_target*frac
                self._pacing_target += max(-delta, min(delta, proposed-self._pacing_target))
            self._pacing_target_at = now
        # Keep cached smoothing state but never publish it as a live target
        # after the qualifying cohort disappears or its reports expire.
        return (self._pacing_target if proposed is not None else None), (
            float(statistics.median(progress)) if proposed is not None and len(progress) >= 3 else None)

    def step_s_p50(self, fragment_id: int, now: float | None = None) -> float:
        """p50 of the live roster's most recently reported step_s (the value
        the boxes read for accumulation alignment); the clock's estimate
        when nobody reports."""
        now = self._now(now)
        vals = [s for s in self._live_roster(int(fragment_id), now).values() if s > 0.0]
        return float(statistics.median(vals)) if vals else float(self._clocks[int(fragment_id)].step_ema)

    # -- admission ---------------------------------------------------------

    def intake(self, env: Envelope, packets: Mapping[tuple[str, str], bytes], now: float | None = None,
               *, predecoded: Mapping[str, tuple[Any, Any]] | None = None,
               auth_verdict: Any = _AUTH_NOT_CHECKED) -> str:
        """Admit or refuse one envelope; returns the reason ("admitted" or
        the refusal). Refusals of the OPEN round's version become
        `rejected:<reason>` rows of its record (prompt re-credit); envelopes
        for any other version are dropped (late == absent; ahead == hydrate)."""
        now = self._now(now)
        p = int(env.fragment_id)
        st = self._states.get(p)
        if st is None:
            return self._refuse(env, REASON_NOT_HOME, None)
        if st.sealed:
            return self._refuse(env, REASON_SEALED, None)
        if self.lease is None or self.lease_lost:
            return self._refuse(env, REASON_LEASE_LOST, None)
        rnd = self._rounds[p]
        if st.stopped or rnd is None:
            # A stopped fragment keeps a PARKING round: the refusal is recorded so the
            # FINAL record names the offer (rejected => full re-credit on the box)
            # instead of leaving it pending to be dropped without re-credit.
            return self._refuse(env, REASON_STOPPED, rnd if st.stopped else None)
        offer_guard = getattr(self, "offer_auth_guard", None)
        if callable(offer_guard):
            # the paged ingest may have asked the hook already (before any decode): one call per offer
            why_auth = offer_guard(env, packets) if auth_verdict is _AUTH_NOT_CHECKED else auth_verdict
            if why_auth:
                self._count(f"trunk_offer_auth_refused:{why_auth}")
                return self._refuse(env, str(why_auth), rnd, unauthenticated=True)
        if self.roster_tracker is not None and self.loop_cfg.dynamic_roster:
            refusal = self.roster_tracker.check_offer_admission(int(env.node_id), int(env.incarnation))
            if refusal is not None:
                if refusal == "revoked":
                    self.revoke_node(int(env.node_id), min_incarnation=int(env.incarnation))
                return self._refuse(env, refusal, rnd)
            if int(env.node_id) not in self.roster:
                why = self._auto_admit_learner(env, st)
                if why:
                    return self._refuse(env, why, rnd)
                if hasattr(self.roster_tracker, "mark_returned"):
                    self.roster_tracker.mark_returned(int(env.node_id))
        elif int(env.node_id) not in self.roster and self.loop_cfg.auto_learners:
            why = self._auto_admit_learner(env, st)
            if why:
                return self._refuse(env, why, rnd)
        # Phase 1: identity / version / slot / bounds / classes on stubbed
        # statistics -- a refused envelope never pays a hash or a decode. A
        # sender that passed identity is a live member whatever follows.
        pre = self._admit(env, st, {lane.cls: _PASS for lane in env.lanes})
        if self.loop_cfg.small_fleet_cohort and (pre.ok or pre.reason not in IDENTITY_REASONS):
            key = (int(env.node_id), int(env.incarnation))
            if key not in self._cohort_first_heard:
                self._cohort_first_heard.setdefault(key, now)
                # Anchor probation before generation refusals or liveness updates.
                if key[1] > int(self.roster[key[0]].incarnation):
                    self._cohort_bumped.add(key)
                if key[0] in self._silent:
                    self._cohort_silent_returned.add(key)
        if env.fragment_generation < self._generations[p].get(f'{env.node_id}:{env.incarnation}', 0):
            return self._refuse(env, 'stale_generation', rnd)
        # GDN2 migration fence (mesh/runtime/gdn2_migration.py): a fragment
        # migrated at lane epoch E refuses every envelope captured below E
        # (pre-migration phantom work) as stale_generation -- an explicit
        # rejected row, never an admission. Absent meta == production behavior.
        if env.fragment_generation < int((st.meta or {}).get('migration_epoch', 0) or 0):
            self._count('trunk_refused:migration_epoch')
            return self._refuse(env, 'stale_generation', rnd)
        if pre.ok or pre.reason not in IDENTITY_REASONS:
            self._note_live(env, rnd, now)
        if not pre.ok:
            return self._refuse(env, pre.reason, rnd)
        if self._router_fragment(p) and any(a.env.node_id == env.node_id and a.env.fragment_generation >= env.fragment_generation
                                            for a in rnd.admitted.values()):
            # One snapshot per node per round; admission is bounded only by the
            # round's close (section 3: deadline = the trunk round deadline), so
            # a snapshot pulled in the closing tick belongs to this round and one
            # pulled after the close is judged by the lag rule in the next. A
            # FRESHER capture (higher generation) replaces the node's snapshot
            # once it has validated (below).
            return self._refuse(env, "duplicate_slot", rnd)
        if self.loop_cfg.density_policy and not self._router_fragment(p):
            policy = self._density[p].active
            if getattr(env, 'density_epoch', -1) != policy.epoch or env.density != policy.rda:
                return self._refuse(env, 'density_policy', rnd)
        view = self.views.get(p, {})
        lanes: dict[str, tuple[bytes, bytes]] = {}
        for lane in env.lanes:
            fresh = packets.get((lane.cls, LANE_FRESH))
            debt = packets.get((lane.cls, LANE_DEBT))
            if fresh is None or len(fresh) != lane.fresh_bytes or cid_of(fresh) != lane.fresh_cid:
                return self._refuse(env, REASON_PAYLOAD_MISMATCH, rnd)
            if lane.has_debt:
                if debt is None or len(debt) != lane.debt_bytes or cid_of(debt) != lane.debt_cid:
                    return self._refuse(env, REASON_PAYLOAD_MISMATCH, rnd)
            elif debt:
                return self._refuse(env, REASON_PAYLOAD_MISMATCH, rnd)
            fresh_b, debt_b = bytes(fresh), bytes(debt or b"")
            if lane.cls == "router_avg":
                from mesh.runtime.trunk_syncer.router_avg import validate_packet, enabled
                try:
                    if not enabled() or debt_b:
                        raise ValueError("router family disabled or debt present")
                    validate_packet(env, fresh_b, view[lane.cls])
                    why = None
                except (ValueError, KeyError, TypeError) as exc:
                    why = str(exc)
            else:
                why = self.identity_fn(env, lane, fresh_b, debt_b, view.get(lane.cls))
            if why:
                return self._refuse(env, str(why), rnd)
            dense_indices = ()
            if lane.cls == CLS_AVG and os.environ.get('MESH_GDN2_SCALAR_SYNC') == 'trunk_avg':
                from mesh.runtime.gdn2_scalar_names import is_recurrent_dyn_scalar, is_recurrent_core_bulk
                dense_indices = tuple(i for i, key in enumerate(getattr(view.get(lane.cls), 'keys', ()))
                                      if is_recurrent_dyn_scalar(key) or is_recurrent_core_bulk(key))
            if self.loop_cfg.density_policy and lane.cls != "router_avg" and not policy.matches_frame(lane.cls, fresh_b, dense_indices=dense_indices):
                return self._refuse(env, 'density_geometry', rnd)
            lanes[lane.cls] = (fresh_b, debt_b)
        stats: dict[str, Mapping[str, float]] = {}
        cap_k = int(self.loop_cfg.max_cohort_per_round)
        is_standby_offer = False
        cov_unscheduled = False
        if cap_k > 0 and int(rnd.cov_m) > 0:
            # Sealed coverage schedule: an offer outside its learner's turn is
            # held as header-only standby and is NEVER merged (recorded
            # ``not_scheduled`` at close); a scheduled offer beyond the cap is
            # ordinary overflow standby.
            _cov_member = self.roster.get(int(env.node_id))
            _cov_owner = bool(_cov_member is not None and _cov_member.owner)
            self._cov_added_at.setdefault(int(env.node_id), float(now))
            if self._coverage_scheduled(p, int(rnd.version), int(env.node_id), int(rnd.cov_m),
                                        rnd.cov_salt, rnd.cov_started, rnd.cov_rot):
                if not _cov_owner:
                    rnd.cov_arrivals.add(int(env.node_id))
                    _rot_state = self._cov_rot.get(p)
                    if _rot_state is not None and _rot_state["rot"] == int(rnd.cov_rot):
                        _rot_state["arrivals"].add(int(env.node_id))
                # The last eighth of the cap is never taken in arrival order:
                # those offers wait as standby and the close fills the reserve
                # least-recently-merged first, so a learner that always arrives
                # late in its class is not starved by an overflowing class.
                direct_cap = cap_k - max(1, cap_k // 8)
                if len(rnd.admitted) >= cap_k or (len(rnd.admitted) >= direct_cap and not _cov_owner):
                    is_standby_offer = True
            else:
                is_standby_offer = True
                cov_unscheduled = True
        elif cap_k > 0:
            in_primary = (not rnd.primary_stratum) or (int(env.node_id) in rnd.primary_stratum)
            if (not in_primary) or (len(rnd.admitted) >= cap_k):
                is_standby_offer = True
        use_streaming_defer_decode = (
            (self.loop_cfg.streaming_intake_decode or is_standby_offer)
            and rnd.accumulator is not None
            and not self._router_fragment(p)
            and self.stats_fn is csrc_lane_stats
        )
        decoded_lanes: dict[str, tuple[Any, Any]] | None = None
        use_single_decode = (
            not use_streaming_defer_decode
            and rnd.accumulator is not None
            and not self._router_fragment(p)
            and self.stats_fn is csrc_lane_stats
        )
        if use_streaming_defer_decode:
            # Skip redundant full CSRC decode at intake (TRUNK_CADENCE.md §3.3):
            # header binding + CID/size + density geometry already verified above;
            # full decode + finiteness/bounds run ONCE inside merge_class at close
            # (and ZERO times for unselected standby offers!).
            for lane in env.lanes:
                cls = lane.cls
                v_cls = view.get(cls)
                numel = int(getattr(v_cls, "numel", 0) or 0)
                gn = float(getattr(lane, "g_norm", 0.0) or 0.0)
                en = float(getattr(lane, "e_norm", 0.0) or 0.0)
                fin = math.isfinite(gn) and math.isfinite(en) and gn >= 0.0 and en >= 0.0
                rms = (gn / math.sqrt(numel)) if (fin and numel > 0) else 0.0
                stats[cls] = {"finite": fin, "rms": rms, "max_abs": 0.0, "norm": gn if fin else 0.0, "numel": numel}
        elif use_single_decode:
            from mesh.runtime.trunk_syncer.merge import (
                PacketBinding,
                decode_class_packet,
                sparse_vec_lane_stats,
            )
            decoded_lanes = {}
            produced_v = int(st.version) + 1
            for lane in env.lanes:
                cls = lane.cls
                fresh, debt = lanes[cls]
                v_cls = view.get(cls)
                try:
                    if v_cls is None:
                        stats[cls] = dict(self.stats_fn(cls, fresh, debt, v_cls, **({"fixed_order": True} if self.stats_fn is csrc_lane_stats and int(getattr(self._frag_cfg.get(p), "outer_arithmetic", 0) or 0) >= 1 else {})))
                        continue
                    if predecoded is not None and cls in predecoded:
                        f_vec, d_vec = predecoded[cls]
                    else:
                        f_vec = decode_class_packet(
                            fresh, v_cls, cls_name=cls,
                            binding=PacketBinding(p, produced_v, int(env.node_id), LANE_FRESH, str(lane.fresh_cid)),
                        )
                        d_vec = (
                            decode_class_packet(
                                debt, v_cls, cls_name=cls,
                                binding=PacketBinding(p, produced_v, int(env.node_id), LANE_DEBT, str(lane.debt_cid)),
                            )
                            if (debt and self._frag_cfg[p].debt_lane)
                            else None
                        )
                    stats[cls] = sparse_vec_lane_stats(f_vec, d_vec, v_cls)
                    decoded_lanes[cls] = (f_vec, d_vec)
                except Exception as exc:
                    logger.warning("fragment %d offer %s: lane %s decode/stats failed: %s", p, env.offer_id, cls, exc)
                    stats[cls] = {"finite": False, "rms": float("nan"), "max_abs": float("nan")}
        else:
            for cls, (fresh, debt) in lanes.items():
                try:
                    if cls == "router_avg":
                        from mesh.runtime.trunk_syncer.router_avg import decode
                        _, value = decode(fresh)
                        # The lane statistics are DISPLACEMENTS (bounds.max_offer_rms is
                        # a displacement bound): the snapshot's distance from the current
                        # Pub, never the absolute gate weights. The fp32 Pub is cached
                        # per version (it moves only at a record).
                        disp = value.float().reshape(-1)
                        disp.sub_(self._router_pub_f32(p, st))
                        if int(getattr(self._frag_cfg.get(p), "outer_arithmetic", 0) or 0) >= 1 and disp.numel():
                            # sealed outer_arithmetic = 1: the numbers the intake bounds judge, in fixed order
                            from mesh.runtime.trunk_syncer.merge import f64_dot as _f64_dot
                            _sq = _f64_dot(disp, disp)
                            _rms, _norm = math.sqrt(_sq / float(disp.numel())), math.sqrt(_sq)
                        else:
                            _rms, _norm = float(disp.square().mean().sqrt()), float(disp.norm())   # as before the key
                        stats[cls] = dict(finite=True, rms=_rms, max_abs=float(disp.abs().max()), norm=_norm, numel=value.numel())
                    else:
                        stats[cls] = dict(self.stats_fn(cls, fresh, debt, view.get(cls), **({"fixed_order": True} if self.stats_fn is csrc_lane_stats and int(getattr(self._frag_cfg.get(p), "outer_arithmetic", 0) or 0) >= 1 else {})))
                except Exception as exc:  # a decoder crash is a non-finite packet, never a syncer crash
                    logger.warning("fragment %d offer %s: lane %s stats failed: %s", p, env.offer_id, cls, exc)
                    stats[cls] = {"finite": False, "rms": float("nan"), "max_abs": float("nan")}
        adm = self._admit(env, st, stats)
        if not adm.ok:
            return self._refuse(env, adm.reason, rnd)
        if self.loop_cfg.declare_nominal:
            capacity = self.throughput.get(env.node_id)
            nominal = env.nominal_tokens_per_step
            if capacity is None or not 1 <= nominal <= capacity.max_tokens_per_step:
                return self._refuse(env, 'nominal_capacity', rnd)
            previous = self._nominal_declarations.get(env.node_id, (-1, -1))
            sequence = (env.incarnation, env.nominal_sequence)
            if sequence == previous and nominal != capacity.nominal_tokens_per_step:
                return self._refuse(env, 'nominal_capacity_fork', rnd)
            if sequence > previous:
                from dataclasses import replace
                self.throughput[env.node_id] = replace(capacity, nominal_tokens_per_step=nominal)
                self._nominal_declarations[env.node_id] = sequence
                self._refresh_w_full()  # current rounds retain _round_w_full
                self._count('trunk_nominal_redeclared')
        member = self.roster[int(env.node_id)]
        role = self._learner_role_weight(p, member)
        weight = 1.0 if self._router_fragment(p) else contributor_weight(env.c_tokens, env.c_steps, role, quality_exp=self.loop_cfg.weight_quality_exp)
        _guard_intake_scale = 1.0
        if self.update_guards is not None:
            _exp_d = self._frag_cfg[p].density_at_step(max(0, int(st.version) + 1) * int(self._frag_cfg[p].H)) if hasattr(self._frag_cfg[p], "density_at_step") else None
            _base_pub = self._router_pub_f32(p, st) if self._router_fragment(p) else None
            _replaces_router = bool(
                self._router_fragment(p)
                and any(
                    o.env.node_id == env.node_id
                    and o.env.incarnation == env.incarnation
                    and o.env.fragment_generation < env.fragment_generation
                    for o in rnd.admitted.values()
                )
            )
            _gres = self.update_guards.check_intake(
                env=env, lanes=lanes, views=view, head_version=st.version,
                expected_density=_exp_d, weight=weight, now_s=now, base_pub=_base_pub,
                replaces_admitted_router=_replaces_router,
            )
            if not _gres.ok:
                logger.warning(
                    "TRUNK_GUARD_REFUSED fragment=%d offer_id=%s node=%s inc=%s reason=%s",
                    p, env.offer_id, env.node_id, env.incarnation, _gres.reason,
                )
                return self._refuse(env, _gres.reason, rnd)
            if "auth_tokens" in _gres.details and not self._router_fragment(p):
                weight = contributor_weight(
                    int(_gres.details["auth_tokens"]),
                    max(1, int(_gres.details["auth_steps"])),
                    role,
                    quality_exp=self.loop_cfg.weight_quality_exp,
                )
            weight = float(weight) * float(_gres.weight_scale)
            _guard_intake_scale = float(_gres.weight_scale)
        if getattr(self, "offer_capture", None) is not None: self.offer_capture.on_intake(p, env, lanes, weight)  # guards lane hook: bounded offline capture, default off
        self._seen.add(env)
        if self._router_fragment(p):
            for oid, offer in list(rnd.admitted.items()):
                old = offer.env
                if old.node_id == env.node_id and old.incarnation == env.incarnation and old.fragment_generation < env.fragment_generation:
                    del rnd.admitted[oid]
                    rnd.rejected[(int(env.node_id), old.incarnation, oid)] = (old, 'stale_generation')
                    self._clocks[p].note_evicted(owner=offer.owner, in_cohort=False)
                    self._count('trunk_evicted:stale_generation')
        if is_standby_offer:
            # Outside this round's reserved primary stratum: hold lightweight
            # metadata in rnd.standby (backfilled at close if < K primary offers
            # arrived; otherwise explicitly recorded as deferred_cohort_cap).
            if cov_unscheduled:
                stored_packets = {}     # never merged: keep the envelope for the record, not the payload
            elif rnd.accumulator is not None:
                rnd.accumulator.fold_offer_bytes(env, weight, lanes)
                stored_packets = {}
            else:
                stored_packets = lanes
            rnd.standby[env.offer_id] = _Admitted(
                env=env, packets=stored_packets, stats=stats, owner=bool(member.owner), weight=weight,
                guard_intake_scale=_guard_intake_scale,
            )
            if cov_unscheduled:
                rnd.unscheduled.add(env.offer_id)
                self._count("trunk_standby_not_scheduled")
            self._count("trunk_standby")
            return "standby"
        if rnd.accumulator is not None and not self._router_fragment(p):
            # Record offer in canonical zero-RAM streaming store and discard packet bytes (O(1) RAM in N).
            rnd.accumulator.fold_offer_bytes(env, weight, lanes)
            stored_packets: dict[str, tuple[bytes, bytes]] = {}
        else:
            stored_packets = lanes
        rnd.admitted[env.offer_id] = _Admitted(env=env, packets=stored_packets, stats=stats, owner=bool(member.owner), weight=weight,
                                               guard_intake_scale=_guard_intake_scale)
        clock = self._clocks[p]
        if self._live_rounds_active() and self.loop_cfg.p1_partial:
            # Full-window offers arriving within the 2x-median capped deadline earn
            # deadline-extension eligibility; partial-window offers from >2x slower
            # hardware classes are admitted & token-weighted without stretching the
            # fast class's round deadline.
            timely_limit = clock.opened_at + clock.hard_close_s(self._deadline_roster(p, now))
            if int(env.c_steps) >= int(self.loop_cfg.H) and now <= timely_limit:
                self._timely_offers[p].add(env.offer_id)
        elif now <= clock.opened_at + clock.period_s:
            self._timely_offers[p].add(env.offer_id)
        self._clocks[p].note_admitted(owner=bool(member.owner), in_cohort=lane_is_nonzero(stats.get(CLS_RDA)), now=now)
        self._count("trunk_admitted")
        return "admitted"

    def _auto_admit_learner(self, env: Envelope, st: FragmentSyncState) -> str | None:
        """Add ``env.node_id`` to the roster as a LEARNER (SyncerLoopConfig
        ``auto_learners``). Returns a refusal reason, or None once admitted.
        Owners are never minted here; the ceiling refuses loudly. The
        envelope is first admitted against a PROVISIONAL roster entry on
        identity alone (epoch / term / incarnation): a foreign envelope never
        consumes capacity or pins an incarnation (Review #9)."""
        node = int(env.node_id)
        guard = getattr(self, "auto_admit_guard", None)
        if callable(guard):
            refusal = guard(node, int(env.incarnation))
            if refusal:
                self._count(f"trunk_auto_learner_refused:{refusal}")
                return str(refusal)
        auto = getattr(self, "_auto_learners", None)
        if auto is None:
            auto = self._auto_learners = set()
        admitted_rec = None
        if self.roster_tracker is not None:
            refusal = self.roster_tracker.check_offer_admission(node, int(env.incarnation))
            if refusal is not None:
                self._count(f"trunk_auto_learner_refused:{refusal}")
                return str(refusal)
            admitted_rec = self.roster_tracker.is_admitted(node, incarnation=int(env.incarnation))
            if admitted_rec is None:
                self._count("trunk_auto_learner_refused:unadmitted")
                return "unadmitted"
        if admitted_rec is not None:
            max_tokens = int(admitted_rec.max_tokens_per_step)
            active_for_mass = True
            epoch_owners = getattr(self.roster_tracker, "epoch_owner_node_ids", frozenset())
            is_owner = int(node) in epoch_owners
        else:
            max_tokens = int(self.loop_cfg.auto_learner_max_tokens)
            if max_tokens <= 0:
                max_tokens = max((int(t.max_tokens_per_step) for t in self.throughput.values()), default=0)
            if max_tokens <= 0:
                self._count("trunk_auto_learner_refused_no_capacity")
                return "roster_full"
            active_for_mass = bool(self.loop_cfg.ownerless_open_admission and int(self.loop_cfg.quorum_owners) == 0)
            is_owner = False
        member = Member(incarnation=int(env.incarnation), weight=float(self.loop_cfg.learner_weight), owner=is_owner)
        capacity = ThroughputClass(max_tokens, nominal_tokens_per_step=None, active_for_mass=active_for_mass)
        pre = self._admit(env, st, {lane.cls: _PASS for lane in env.lanes},
                          roster={**self.roster, node: member}, throughput={**self.throughput, node: capacity})
        if not pre.ok and pre.reason in IDENTITY_REASONS:
            self._count(f"trunk_auto_learner_refused:{pre.reason}")
            return pre.reason
        # Cap applies to LIVE members only: departed nodes are forgotten.
        auto.intersection_update(self.roster)
        if node not in auto and len(auto) >= int(self.loop_cfg.auto_learners_max):
            self._count("trunk_auto_learner_refused_full")
            return "roster_full"
        self.roster[node] = member
        self.throughput[node] = capacity
        auto.add(node)
        self._count("trunk_auto_learner_admitted")
        self._refresh_w_full()
        logger.info("syncer %s auto-admitted learner n%d (incarnation %d, max_tokens_per_step %d)",
                    self.holder, node, int(env.incarnation), max_tokens)
        return None

    def _admit(self, env: Envelope, st: FragmentSyncState, lane_stats: Mapping[str, Mapping[str, float]],
               *, roster: Mapping[int, Member] | None = None, throughput: Mapping[int, ThroughputClass] | None = None):
        lc = self.loop_cfg
        with st.lock:
            head_version, head_digest = int(st.version), str(st.digest)
        p = int(st.fragment_id)
        eff_term = int(self.term)
        if (
            self._failover_prior_term_version.get(p) == head_version
            and int(env.version) == head_version
            and 0 < int(env.term) <= eff_term
        ):
            eff_term = int(env.term)
        return admit(
            env, run_epoch=self.run_epoch, head_version=head_version, head_digest=head_digest,
            roster=self.roster if roster is None else roster, term=eff_term, seen=self._seen,
            bounds=self._frag_bounds.get(p, self.bounds), lane_stats=lane_stats,
            throughput=self.throughput if throughput is None else throughput, H=lc.H, tau=lc.tau,
            slack_steps=lc.slack_steps, required_classes=self._required.get(p, ()),
            router_previous_digest=(st.meta or {}).get("router_previous_digest"),
        )

    # Refused offers become rows of the round's version record. Two bounds, always on:
    # rows naming one node, and rows of senders the home has not authenticated (not a member,
    # another incarnation or run, refused by the offer authentication), whose node id is only a
    # claim. Refusals beyond a bound are still counted; they are not written into the record.
    MAX_REJECTED_ROWS_PER_NODE = 8
    MAX_UNAUTHENTICATED_REJECTED_ROWS = 256

    def _refuse(self, env: Envelope, reason: str, rnd: _Round | None, *, unauthenticated: bool = False) -> str:
        self._count("trunk_refused")
        self._count(f"trunk_refused:{reason}")
        _said_hooks.home_offer_refused(self, env, reason, unauthenticated=unauthenticated)
        if self.update_guards is not None:
            self.update_guards.record_refusal(env, reason)
        if reason == REASON_STALE_VERSION:
            _m = self.roster.get(int(env.node_id))
            _ck = self._clocks.get(int(env.fragment_id))
            if _m is not None and _m.owner and _ck is not None and _ck.is_open:
                # measurement only: an owner's offer that reached this home after its round had closed
                logger.info("fragment %d: owner %d offer for version %d arrived %.1f s after that round closed "
                            "(open version %s)", int(env.fragment_id), int(env.node_id), int(env.version),
                            float(self._clock()) - float(_ck.opened_at), _ck.version)
        if reason == REASON_STALE_VERSION and self._cov_prev:
            prev = self._cov_prev.get(int(env.fragment_id))
            rot_state = self._cov_rot.get(int(env.fragment_id))
            if (prev is not None and rot_state is not None and int(env.version) == prev[0]
                    and self._coverage_scheduled(int(env.fragment_id), prev[0], int(env.node_id),
                                                 prev[1], prev[2], prev[3], prev[4])):
                # in turn, but it reached the home after its round had closed: still a participant
                rot_state["late"].add(int(env.node_id))
        if (
            rnd is not None and int(env.version) == rnd.version
            and reason not in (REASON_STALE_VERSION, REASON_UNKNOWN_VERSION)
            and env.offer_id not in rnd.admitted
            and not self._already_rejected(rnd, env.offer_id)
        ):
            rows = rnd.rejected
            if isinstance(rows, _RejectedRows):
                member = self.roster.get(int(env.node_id))
                if (unauthenticated or reason in IDENTITY_REASONS or member is None
                        or int(member.incarnation) != int(env.incarnation)):
                    if rows.unauthenticated >= self.MAX_UNAUTHENTICATED_REJECTED_ROWS:
                        rows.capped += 1
                        self._count("trunk_rejected_rows_capped")
                        return reason
                    rows.unauthenticated += 1
                capped_before = rows.capped
                rows[(env.node_id, env.incarnation, env.offer_id)] = (env, reason)
                if rows.capped != capped_before:
                    self._count("trunk_rejected_rows_capped")
            else:
                rows[(env.node_id, env.incarnation, env.offer_id)] = (env, reason)
        return reason

    @staticmethod
    def _already_rejected(rnd: _Round, offer_id: str) -> bool:
        rows = rnd.rejected
        if isinstance(rows, _RejectedRows):
            return offer_id in rows.offer_ids
        return any(k[2] == offer_id for k in rows)

    # -- close -------------------------------------------------------------

    def _cohort(self, p: int, version: int, admitted: Sequence[_Admitted], owners: int) -> Cohort:
        envs = sorted_envelopes([a.env for a in admitted])
        packets: dict[tuple[str, str], tuple[bytes, bytes]] = {}
        weights: dict[str, float] = {}
        for a in admitted:
            weights[a.env.offer_id] = float(a.weight)
            for cls, pair in a.packets.items():
                packets[(a.env.offer_id, cls)] = pair
        return Cohort(fragment_id=p, version=int(version), envelopes=envs, packets=packets, weights=weights, owners=int(owners))

    def _n_used(self, a: _Admitted, cls: str, cand: _Candidate | None) -> float:
        if cand is not None:
            table = getattr(cand.merges.get(cls), "n_used", None)
            if isinstance(table, Mapping) and a.env.offer_id in table:
                f = _num(table[a.env.offer_id])
                if f is not None:
                    return max(0.0, f)
        stats = a.stats.get(cls) or {}
        norm = _num(stats.get("norm")) or 0.0
        numel = _num(stats.get("numel")) or 0.0
        clip = float(self.bounds.max_offer_rms)
        if numel > 0 and math.isfinite(clip):
            norm = min(norm, clip * math.sqrt(numel))
        return max(0.0, norm)

    def _rows(self, rnd: _Round, admitted: Sequence[_Admitted], *, kind: str, reason: str, cand: _Candidate | None) -> tuple[Contributor, ...]:
        rows: list[Contributor] = []
        required = tuple(self._required.get(int(rnd.fragment_id), ()))
        for a in admitted:
            if kind == KIND_UPDATE and required and tuple(sorted(a.env.classes)) != required:
                # admission enforces presence; an accepted row must still account for
                # EXACTLY the fragment's class set (math review Review 13 / Review 6)
                raise SyncerError(
                    f"fragment {rnd.fragment_id}: accepted envelope {a.env.offer_id!r} carries classes "
                    f"{a.env.classes} but the layout has {required}"
                )
            per_class = {}
            _row_clips = getattr(a, "_guard_clip_scales", None) or {}
            _row_cls_w = getattr(a, "_guard_class_weights", None) or {}
            _row_ramp = getattr(a, "_guard_ramp_rounds", None) or {}
            _row_rep = getattr(a, "_guard_rep_scales", None) or {}
            _ramp_r = int(getattr(getattr(self.update_guards, "young_ramp", None), "ramp_rounds", 0) or 0)
            _router_pins = getattr(getattr(cand, "publication", None), "guard_router_pins", None) or {}
            for lane in a.env.lanes:
                if kind == KIND_UPDATE:
                    step = cand.steps.get(lane.cls) if cand is not None else None
                    s_debt = _num(getattr(step, "s_debt", 0.0)) if step is not None else 0.0
                    s_debt = min(1.0, max(0.0, s_debt or 0.0))
                    n_used = self._n_used(a, lane.cls, cand)
                else:
                    s_debt, n_used = 0.0, 0.0
                pc_entry = {"g_norm": lane.g_norm, "e_norm": lane.e_norm, "n_used": n_used, "s_debt": s_debt}
                if kind == KIND_UPDATE and lane.cls in _row_clips and float(_row_clips[lane.cls]) < 1.0 - 1e-9:
                    pc_entry["guard_clip_scale"] = float(_row_clips[lane.cls])
                if kind == KIND_UPDATE and lane.cls in _row_cls_w and abs(float(_row_cls_w[lane.cls]) - float(a.weight)) > 1e-12:
                    pc_entry["guard_weight"] = float(_row_cls_w[lane.cls])
                # What the weight came from in this home's own state (see GuardClassPlan), only where it is
                # not the plain case: a new identity's ramp position (absent: established), the reputation
                # factor at the merge and the one in force at arrival (absent: 1).
                if kind == KIND_UPDATE and lane.cls in _row_ramp and int(_row_ramp[lane.cls]) < _ramp_r:
                    pc_entry["guard_ramp_rounds"] = float(int(_row_ramp[lane.cls]))
                if kind == KIND_UPDATE and lane.cls in _row_rep and float(_row_rep[lane.cls]) != 1.0:
                    pc_entry["guard_rep_scale"] = float(_row_rep[lane.cls])
                if kind == KIND_UPDATE and (_row_ramp or _row_rep) and float(getattr(a, "guard_intake_scale", 1.0)) != 1.0:
                    pc_entry["guard_intake_scale"] = float(a.guard_intake_scale)
                if kind == KIND_UPDATE and lane.cls == "router_avg" and a.env.offer_id in _router_pins:
                    # a guarded router mean: what a replay needs of this snapshot (router_avg.publish_pinned_mean)
                    pc_entry["guard_clip_scale"], pc_entry["guard_router_weight"] = _router_pins[a.env.offer_id]
                per_class[lane.cls] = pc_entry
            rows.append(Contributor(
                node_id=a.env.node_id, incarnation=a.env.incarnation, offer_id=a.env.offer_id,
                c_tokens=a.env.c_tokens, c_steps=a.env.c_steps,
                weight=float(a.weight) if kind == KIND_UPDATE else 0.0,
                per_class=per_class, disposition=ACCEPTED if kind == KIND_UPDATE else rejected(reason),
                step_s=a.env.step_s, density=a.env.density,
                fragment_generation=a.env.fragment_generation,
            ))
        _cohort_refused = getattr(rnd, "guard_cohort_refused", None) or {}
        for env, why in rnd.rejected.values():
            per_class = {
                lane.cls: {"g_norm": lane.g_norm, "e_norm": lane.e_norm, "n_used": 0.0, "s_debt": 0.0}
                for lane in env.lanes
            }
            if kind == KIND_UPDATE and str(env.offer_id) in _cohort_refused:
                # refused by a guard inside the merge, in the cohort of the fold the round closed with: it
                # counted as cohort evidence, at the weight it was admitted with
                for _pc in per_class.values():
                    _pc["guard_cohort"] = 1.0
                    if float(_cohort_refused[str(env.offer_id)]) != 1.0:
                        _pc["guard_intake_scale"] = float(_cohort_refused[str(env.offer_id)])
            rows.append(Contributor(
                node_id=env.node_id, incarnation=env.incarnation, offer_id=env.offer_id,
                c_tokens=env.c_tokens, c_steps=env.c_steps, weight=0.0,
                per_class=per_class, disposition=rejected(why),
                step_s=env.step_s, density=env.density,
                fragment_generation=env.fragment_generation,
            ))
        return sort_contributors(rows)

    def _stats(self, decision: CloseDecision, admitted: Sequence[_Admitted], rnd: _Round, owners: int, n_rda: int, cand: _Candidate | None, service_s: float, step_s_p50: float) -> dict:
        out = base_record_stats()
        # Preserve operational liveness telemetry; deadline eligibility is a
        # separate concept and must not make connected islands disappear.
        live_all = self._live_roster(int(rnd.fragment_id), self._now(None))
        late_all = self._clocks[int(rnd.fragment_id)].late_members(live_all)
        out.update({
            "owners": float(owners), "n_admitted": float(len(admitted)), "n_rda": float(n_rda),
            "n_rejected": float(len(rnd.rejected)), "close_early": 1.0 if decision.reason == "early" else 0.0,
            "grace_s": float(decision.grace_s), "waited_s": float(decision.waited_s),
            "period_s": float(decision.period_s), "service_s": float(service_s),
            # review round 3: what the boxes read for accumulation alignment, and lateness
            "step_s_p50": float(step_s_p50), "late_fraction": float(len(late_all) / max(1, len(live_all))),
            "live_members": float(len(live_all)), "late_members": float(len(late_all)),
            "pending_members": float(decision.pending), "w_full": float(self._round_w_full.get(int(rnd.fragment_id), self.w_full)),
        })
        if self.loop_cfg.pacing_capacity:
            capacity, progress = self._capacity_policy(self._now(None))
            out["pacing_capacity_valid"] = float(capacity is not None)
            if progress is not None:
                out["pacing_cohort_progress"] = progress
        if cand is None:
            return out
        merge_keys: set[str] = set()
        fixed_order = float((getattr(cand, "delta", None) or {}).get("outer_arithmetic", 0.0) or 0.0) >= 1.0
        for cls, m in cand.merges.items():
            for name in ("cons", "N", "amp", "mass", "rho", "n_admitted", "n_nonzero", "n_rda", "density", "radial_excess"):
                f = _num(getattr(m, name, None))
                if f is not None:
                    out[f"{cls}.{name}"] = f
                    merge_keys.add(f"{cls}.{name}")
            for name, attr in (("qbar_norm", "Qbar"), ("F_norm", "F"), ("Dd_norm", "Dd")):
                f = _tensor_norm(getattr(m, attr, None), fixed_order)
                if f is not None and math.isfinite(f):
                    out[f"{cls}.{name}"] = f
                    merge_keys.add(f"{cls}.{name}")
            _flatten(f"{cls}.merge.", getattr(m, "stats", None), out)
        for cls, s in cand.steps.items():
            f = _num(getattr(s, "s_debt", None))
            if f is not None:
                out[f"{cls}.s_debt"] = f
            for name, attr in (("M_norm", "M"), ("D_exact_norm", "D_exact"), ("u_norm", "u_new")):
                f = _tensor_norm(getattr(s, attr, None), fixed_order)
                if f is not None and math.isfinite(f):
                    out[f"{cls}.{name}"] = f
            # the step's own stats: never over the merge's keys (the outer arm
            # reports its APPLIED mass, which CONTROL pins to 1)
            step_stats: dict[str, float] = {}
            _flatten(f"{cls}.", getattr(s, "stats", None), step_stats)
            for k, v in step_stats.items():
                if k not in merge_keys:
                    out[k] = v
            _flatten(f"{cls}.step.", getattr(s, "stats", None), out)
        _flatten("pub.", getattr(cand.publication, "stats", None), out)
        out.update(cand.persist_stats)
        # r0 / xs (section 4.5 c) when S1b provides them: the rda class first,
        # then any class; from step.stats, the merge result or the step result.
        for key in ("r0", "xs"):
            val = None
            for cls in (CLS_RDA, *sorted(cand.steps)):
                step, merge = cand.steps.get(cls), cand.merges.get(cls)
                if step is None:
                    continue
                st_stats = getattr(step, "stats", None)
                if isinstance(st_stats, Mapping) and key in st_stats:
                    val = _num(st_stats[key])
                if val is None:
                    val = _num(getattr(merge, key, None))
                if val is None:
                    val = _num(getattr(step, key, None))
                if val is not None:
                    break
            if val is not None:
                out[key] = val
        out.update({k: float(v) for k, v in cand.delta.items()})
        return out

    def _rebuild_round_accumulator(self, p: int, rnd: _Round, admitted: Sequence[_Admitted], round_cfg: Any):
        """Stream-rebuild a dirty fold-at-intake accumulator (after a rare mid-round
        incarnation/generation eviction) from retained relay envelopes in bounded pages."""
        from mesh.runtime.trunk_syncer.merge import IncrementalRoundAccumulator

        blob_fetcher = getattr(self.transport, "fetch_blob", None)
        fresh_acc = IncrementalRoundAccumulator(
            p, int(rnd.version), round_cfg, self.views[p],
            blob_fetcher=blob_fetcher if callable(blob_fetcher) else None,
        )
        wanted = {a.env.offer_id: a for a in admitted}
        remaining = set(wanted)
        # First fold any offer whose packets happen to be in memory
        for oid in list(remaining):
            a = wanted[oid]
            if a.packets:
                for lane in a.env.lanes:
                    acc_cls = fresh_acc.classes.get(lane.cls)
                    if acc_cls is not None and lane.cls in a.packets:
                        acc_cls.fold_bytes(a.env, lane, a.weight, a.packets[lane.cls][0], a.packets[lane.cls][1])
                remaining.discard(oid)
        # Stream remaining offers from the transport starting at rnd.open_seq (bounded pages!)
        cursor = max(0, int(rnd.open_seq) - 1) if rnd.open_seq > 0 else 0
        page_env_cap = max(1, min(64, int(self.loop_cfg.ingest_max_envelopes)))
        page_byte_cap = max(1, min(32 * 1024 * 1024, int(self.loop_cfg.ingest_max_bytes)))
        while remaining:
            items = _pull_envelopes_bounded(
                self.transport, [p], cursor,
                max_envelopes=page_env_cap, max_bytes=page_byte_cap,
            )
            if not items:
                break
            max_seq = cursor
            for seq, env, pkts in items:
                max_seq = max(max_seq, int(seq))
                if env.offer_id not in remaining:
                    continue
                a = wanted[env.offer_id]
                for lane in a.env.lanes:
                    acc_cls = fresh_acc.classes.get(lane.cls)
                    if acc_cls is not None:
                        fb = bytes(pkts.get((lane.cls, LANE_FRESH), b""))
                        db = bytes(pkts.get((lane.cls, LANE_DEBT), b""))
                        acc_cls.fold_bytes(a.env, lane, a.weight, fb, db)
                remaining.discard(env.offer_id)
            if max_seq <= cursor:
                break
            cursor = max_seq
        if remaining:
            raise SyncerError(f"fragment {p}: eviction rebuild missing {len(remaining)} retained offers from transport")
        self._count("trunk_fold_rebuilt")
        return fresh_acc

    def _close_round(self, p: int, decision: CloseDecision, now: float, live: Mapping[int, float] | None = None) -> VersionRecord:
        st = self._states[p]
        rnd = self._rounds[p]
        assert rnd is not None
        clock = self._clocks[p]
        step_s_p50 = self.published_step_s_p50(p, now)
        t0 = self._now(None)
        _ug_begin = getattr(self.update_guards, "begin_round", None)
        if callable(_ug_begin):
            # sealed recorded ledger: the ledger time and the frontier this round's merge reads (and its
            # record carries). Nothing without the key.
            _ug_begin(p, int(st.version) + 1)
        if self.roster_tracker is not None and self.loop_cfg.dynamic_roster:
            dropped_pre_close = False
            for oid, offer in list(rnd.admitted.items()):
                refusal = self.roster_tracker.check_offer_admission(
                    int(offer.env.node_id), int(offer.env.incarnation),
                )
                if refusal in ("revoked", "admission_unconfirmed"):
                    del rnd.admitted[oid]
                    if rnd.accumulator is not None:
                        rnd.accumulator.drop_offer(oid)
                    rnd.rejected[(int(offer.env.node_id), int(offer.env.incarnation), oid)] = (offer.env, refusal)
                    clock.note_evicted(
                        owner=bool(offer.owner),
                        in_cohort=lane_is_nonzero(offer.stats.get(CLS_RDA)),
                    )
                    self._count(f"trunk_evicted:{refusal}")
                    dropped_pre_close = True
            for _refusal_s in ("revoked", "admission_unconfirmed"):
                self._drop_standby(
                    rnd, lambda e: self.roster_tracker.check_offer_admission(int(e.node_id), int(e.incarnation)) == _refusal_s,
                    _refusal_s)
        # Stratified-rotation cohort cap & backfill (TRUNK_CADENCE.md §3.1):
        # Never first-come! Backfill up to K from standby ordered by least-recently-merged,
        # and record every unselected standby offer explicitly as deferred_cohort_cap.
        cap_k = int(self.loop_cfg.max_cohort_per_round)
        if cap_k > 0:
            lmap = self._last_merged_version.setdefault(p, {})
            if rnd.unscheduled:
                from mesh.runtime.trunk_syncer.coverage import NOT_SCHEDULED
                for oid_u in list(rnd.unscheduled):
                    offer_u = rnd.standby.pop(oid_u, None)
                    if offer_u is None:
                        continue
                    if rnd.accumulator is not None:
                        rnd.accumulator.drop_offer(oid_u)
                    rnd.rejected[(int(offer_u.env.node_id), int(offer_u.env.incarnation), str(oid_u))] = (
                        offer_u.env, NOT_SCHEDULED,
                    )
                    self._count("trunk_not_scheduled")
                rnd.unscheduled.clear()
            if len(rnd.admitted) < cap_k and rnd.standby:
                ordered_standby = sorted(
                    list(rnd.standby.items()),
                    key=lambda kv: (
                        lmap.get(int(kv[1].env.node_id), -1),
                        _stratum_mix(p, int(rnd.version), int(kv[1].env.node_id)),
                    ),
                )
                need = cap_k - len(rnd.admitted)
                # A promotion is an admission: it is re-checked against what the home knows NOW.
                # The entry was judged when it arrived; since then its node may have left the
                # roster (a revocation evicts it), restarted (a newer incarnation) or moved to a
                # newer fragment generation, and one node is never in a cohort twice.
                cohort_nodes = {int(a.env.node_id) for a in rnd.admitted.values()}
                for oid_s, offer_s in ordered_standby:
                    if need <= 0:
                        break
                    env_s = offer_s.env
                    nid_s, inc_s = int(env_s.node_id), int(env_s.incarnation)
                    member_s = self.roster.get(nid_s)
                    if member_s is None:
                        why_s = "not_member"
                    elif inc_s != int(member_s.incarnation):
                        why_s = "stale_incarnation"
                    elif (not self._router_fragment(p)
                          and int(env_s.fragment_generation) < int(self._generations[p].get(f"{nid_s}:{inc_s}", 0))):
                        why_s = "stale_generation"
                    elif nid_s in cohort_nodes:
                        why_s = "duplicate_slot"
                    else:
                        why_s = ""
                    rnd.standby.pop(oid_s, None)
                    if why_s:
                        if rnd.accumulator is not None:
                            rnd.accumulator.drop_offer(oid_s)
                        rnd.rejected[(nid_s, inc_s, str(oid_s))] = (env_s, why_s)
                        self._count(f"trunk_standby_evicted:{why_s}")
                        continue
                    rnd.admitted[oid_s] = offer_s
                    cohort_nodes.add(nid_s)
                    need -= 1
                    self._count("trunk_standby_promoted")
            if rnd.standby:
                for oid_d, offer_d in list(rnd.standby.items()):
                    if rnd.accumulator is not None:
                        rnd.accumulator.drop_offer(oid_d)
                    rnd.rejected[(int(offer_d.env.node_id), int(offer_d.env.incarnation), str(oid_d))] = (
                        offer_d.env, "deferred_cohort_cap",
                    )
                    self._count("trunk_deferred_cohort_cap")
                rnd.standby.clear()
        admitted = sorted(rnd.admitted.values(), key=lambda a: (a.env.node_id, a.env.incarnation, a.env.offer_id))
        owners = sum(1 for a in admitted if a.owner)
        n_rda = sum(1 for a in admitted if lane_is_nonzero(a.stats.get(CLS_RDA)))
        version_new = int(st.version) + 1
        round_cfg = self._frag_cfg[p]
        if self.loop_cfg.small_fleet_cohort:
            round_cfg = dc_replace(round_cfg, min_cohort=self._cohort_minimum(p))
        capture_density = {}
        if self.loop_cfg.density_policy:
            active = self._density[p].active
            round_cfg = dc_replace(round_cfg, density_schedule=f'0:{active.rda}', sensitive_density=active.avg)
            capture_density = {'capture_density.rda': active.rda, 'capture_density.avg': active.avg}
        cand: _Candidate | None = None
        halt_detail = ""
        rc_controls, rc_sequence = self._outer_controls_for(p)
        router_round = self._router_fragment(p)
        _guard_reclose_depth = 0
        while True:
            if router_round:
                _r_roster_n = len(self._router_quorum_roster(p, now))
                if cap_k > 0:
                    _r_roster_n = min(_r_roster_n, cap_k)
                _r_quorum = max(1, math.ceil(0.5 * _r_roster_n))
            else:
                _r_quorum = 0
            if router_round and len(admitted) < _r_quorum:
                self._count("router_avg.empty_rounds" if not admitted else "router_avg.sub_quorum_rounds")
                self._rounds[p] = None
                clock.close(decision, now, sync_s=0.0)
                self._open_round(p, now)
                return None
            if not router_round and owners < self._frag_quorum[p]:
                cand = None
                kind, reason = KIND_NOOP, REASON_QUORUM
                break
            if not router_round and n_rda < self._cohort_minimum(p):
                cand = None
                kind, reason = KIND_NOOP, REASON_COHORT
                break
            if self._live_rounds_active():
                live_w = self._live_w_full_for_round(p, now, admitted)
                if cap_k > 0 and len(admitted) > 0:
                    adm_w = sum(float(a.weight) for a in admitted)
                    self._round_w_full[p] = min(live_w, adm_w * (float(cap_k) / float(len(admitted))))
                else:
                    self._round_w_full[p] = live_w
            use_premerged = rnd.accumulator is not None and not router_round
            if use_premerged:
                acc = rnd.accumulator
                if acc.needs_rebuild:
                    acc = self._rebuild_round_accumulator(p, rnd, admitted, round_cfg)
                envs_sorted = sorted_envelopes([a.env for a in admitted])
                weights_map = {a.env.offer_id: float(a.weight) for a in admitted}
                _ug_kw = {"update_guards": self.update_guards} if self.update_guards is not None else {}
                premerged = acc.finalize_merges(
                    envs_sorted, weights_map, w_full=self._round_w_full[p], cfg=round_cfg, **_ug_kw,
                )
                cohort = None
                cand = self.engine.compute(
                    st, None, version=version_new, views=self.views.get(p), w_full=self._round_w_full[p],
                    cfg=round_cfg, bounds=self._frag_bounds[p], controls=rc_controls, controls_sequence=rc_sequence,
                    premerged=premerged,
                )
            else:
                cohort = self._cohort(p, st.version, admitted, owners)
                cand = self.engine.compute(
                    st, cohort, version=version_new, views=self.views.get(p), w_full=self._round_w_full[p],
                    cfg=round_cfg, bounds=self._frag_bounds[p], controls=rc_controls, controls_sequence=rc_sequence,
                )
            fetch_failed_oids = {
                str(r["offer_id"])
                for m in (cand.merges or {}).values()
                for r in (getattr(m, "rows", ()) or ())
                if isinstance(r, Mapping) and r.get("dropped") == "fetch_failed" and r.get("offer_id")
            }
            if fetch_failed_oids:
                kept: list[_Admitted] = []
                for a in admitted:
                    oid = str(a.env.offer_id)
                    if oid in fetch_failed_oids:
                        rnd.admitted.pop(oid, None)
                        if rnd.accumulator is not None:
                            rnd.accumulator.drop_offer(oid)
                        rnd.rejected[(int(a.env.node_id), int(a.env.incarnation), oid)] = (a.env, "fetch_failed")
                        clock.note_evicted(
                            owner=bool(a.owner),
                            in_cohort=lane_is_nonzero(a.stats.get(CLS_RDA)),
                        )
                        self._count("trunk_evicted:fetch_failed")
                    else:
                        kept.append(a)
                admitted = kept
                owners = sum(1 for a in admitted if a.owner)
                n_rda = sum(1 for a in admitted if lane_is_nonzero(a.stats.get(CLS_RDA)))
                cand = None
                continue
            if self.update_guards is not None and router_round and cand is not None:
                router_dropped = self.update_guards.pop_router_drops(p, int(st.version) + 1)
                if router_dropped:
                    kept_r: list[_Admitted] = []
                    for a in admitted:
                        oid = str(a.env.offer_id)
                        if oid in router_dropped:
                            why_r = router_dropped[oid]
                            rnd.admitted.pop(oid, None)
                            rnd.rejected[(int(a.env.node_id), int(a.env.incarnation), oid)] = (a.env, why_r)
                            clock.note_evicted(owner=bool(a.owner), in_cohort=False)
                            self._count(f"trunk_evicted:{why_r}")
                        else:
                            kept_r.append(a)
                    admitted = kept_r
                    owners = sum(1 for a in admitted if a.owner)
                    if not admitted:
                        # the guards refused every snapshot: nothing was averaged (the publication is the
                        # unchanged state). A NOOP, as for a trunk fragment whose cohort the guards emptied:
                        # the refused learners are in the record and the guards' state hears of the round.
                        cand = None
                        kind, reason = KIND_NOOP, REASON_COHORT
                        self._count("router_avg.guard_noop_rounds")
                        break
            if self.update_guards is not None and not router_round and cand is not None and cand.merges:
                guard_dropped: dict[str, str] = {}
                kept_by_cls: dict[str, dict[str, Mapping[str, Any]]] = {}
                for _c_name, _mres in cand.merges.items():
                    kept_by_cls[_c_name] = {}
                    for _r in (getattr(_mres, "rows", ()) or ()):
                        if not isinstance(_r, Mapping) or not _r.get("offer_id"):
                            continue
                        _oid = str(_r["offer_id"])
                        _drop = str(_r.get("dropped", "") or "")
                        if _drop.startswith("guard_"):
                            guard_dropped.setdefault(_oid, _drop.split(":", 1)[0])
                        elif not _drop or (_drop == "zero_packet" and _r.get("guard_zero_ruled")):
                            # (the second: sealed update_guards.zero_fresh_guarded, an all-zero fresh
                            # packet whose weight the guards' rule made; without the key no row is marked)
                            kept_by_cls[_c_name][_oid] = _r
                rnd.guard_cohort_refused = {}
                if guard_dropped:
                    cross_cls_dirty = any(
                        _oid in kept_by_cls.get(_cn, {})
                        for _oid in guard_dropped
                        for _cn in kept_by_cls
                    )
                    kept_g: list[_Admitted] = []
                    for a in admitted:
                        oid = str(a.env.offer_id)
                        if oid in guard_dropped:
                            why_g = guard_dropped[oid]
                            rnd.guard_cohort_refused[oid] = float(getattr(a, "guard_intake_scale", 1.0))
                            rnd.admitted.pop(oid, None)
                            if rnd.accumulator is not None:
                                rnd.accumulator.drop_offer(oid)
                            rnd.rejected[(int(a.env.node_id), int(a.env.incarnation), oid)] = (a.env, why_g)
                            clock.note_evicted(
                                owner=bool(a.owner),
                                in_cohort=lane_is_nonzero(a.stats.get(CLS_RDA)),
                            )
                            self._count(f"trunk_evicted:{why_g}")
                        else:
                            kept_g.append(a)
                    admitted = kept_g
                    owners = sum(1 for a in admitted if a.owner)
                    n_rda = sum(1 for a in admitted if lane_is_nonzero(a.stats.get(CLS_RDA)))
                    if (
                        (cross_cls_dirty and _guard_reclose_depth < 2)
                        or owners < self._frag_quorum[p]
                        or n_rda < self._cohort_minimum(p)
                    ):
                        _guard_reclose_depth += 1
                        cand = None
                        rnd.guard_cohort_refused = {}      # folded again without them
                        continue
                # Sync surviving admitted rows with exact post-guard weight, clipped g_norm/e_norm, and clip_scales
                synced_adm: list[_Admitted] = []
                for a in admitted:
                    oid = str(a.env.offer_id)
                    rda_row = kept_by_cls.get(CLS_RDA, {}).get(oid)
                    any_row = rda_row or next((kept_by_cls[cn][oid] for cn in sorted(kept_by_cls) if oid in kept_by_cls[cn]), None)
                    new_w = float(any_row["weight"]) if (any_row is not None and "weight" in any_row) else float(a.weight)
                    new_lanes = []
                    row_clips: dict[str, float] = {}
                    row_cls_w: dict[str, float] = {}
                    row_ramp: dict[str, int] = {}
                    row_rep: dict[str, float] = {}
                    for ln in a.env.lanes:
                        cr = kept_by_cls.get(ln.cls, {}).get(oid)
                        if cr is not None:
                            if "guard_ramp_rounds" in cr:
                                row_ramp[ln.cls] = int(cr["guard_ramp_rounds"])
                            if "guard_rep_scale" in cr:
                                row_rep[ln.cls] = float(cr["guard_rep_scale"])
                            new_lanes.append(dc_replace(
                                ln,
                                g_norm=float(cr.get("g_norm", ln.g_norm)),
                                e_norm=float(cr.get("e_norm", ln.e_norm)),
                            ))
                            if "guard_clip_scale" in cr:
                                row_clips[ln.cls] = float(cr["guard_clip_scale"])
                            if "weight" in cr:
                                row_cls_w[ln.cls] = float(cr["weight"])
                        else:
                            new_lanes.append(ln)
                    new_env = dc_replace(a.env, lanes=tuple(new_lanes))
                    new_a = dc_replace(a, env=new_env, weight=new_w)
                    if row_clips:
                        setattr(new_a, "_guard_clip_scales", row_clips)
                    if row_cls_w:
                        setattr(new_a, "_guard_class_weights", row_cls_w)
                    if row_ramp:
                        setattr(new_a, "_guard_ramp_rounds", row_ramp)
                    if row_rep:
                        setattr(new_a, "_guard_rep_scales", row_rep)
                    synced_adm.append(new_a)
                admitted = synced_adm
            guard = self._switch_guard.get(p)
            if guard is not None and cand.halt is None and float(cand.delta.get("agg_rms", 0.0)) > guard > 0.0:
                # first post-switch step: capped at the previous version's applied
                # norm (review finding 8); the scale is recorded for replay
                scale = guard / float(cand.delta["agg_rms"])
                cand = self.engine.compute(
                    st, cohort, version=version_new, views=self.views.get(p), w_full=self._round_w_full[p],
                    cfg=round_cfg, bounds=self._frag_bounds[p], step_scale=scale,
                    controls=rc_controls, controls_sequence=rc_sequence,
                    premerged=premerged if use_premerged else None,
                )
                self._count("trunk_switch_guard")
            if use_premerged:
                cand.delta["fold_at_intake"] = 1.0
            if cand.halt == ZERO_UPDATE:
                kind, reason = KIND_NOOP, REASON_COHORT          # exact cancellation is not an update (4.2)
                logger.info("fragment %d version %d: zero update (exact cancellation): NOOP cohort", p, version_new)
            elif cand.halt is not None:
                kind, reason, halt_detail = KIND_NOOP, REASON_HALT, cand.halt
                logger.error("fragment %d version %d: HALT (%s) %s", p, version_new, cand.halt, cand.delta)
            else:
                kind, reason = KIND_UPDATE, REASON_NONE
            break
        blob: bytes | None = None
        blob_cid = ""
        digest = st.digest
        if kind == KIND_UPDATE:
            assert cand is not None
            blob = bytes(cand.publication.blob)
            blob_cid = cid_of(blob)
            digest = str(cand.publication.digest)
        service_s = max(0.0, self._now(None) - t0)
        stats = self._stats(decision, admitted, rnd, owners, n_rda, cand if kind == KIND_UPDATE else None, service_s, step_s_p50)
        stats.update(capture_density)
        _ug_stamp = getattr(self.update_guards, "round_stamp_stats", None)
        if callable(_ug_stamp):
            stats.update(_ug_stamp(p, int(version_new)))      # empty unless the recorded ledger is sealed
        _ug_age = getattr(self.update_guards, "grant_age_stats", None)
        if callable(_ug_age):
            # empty unless this record refuses an offer for the age of a grant it cites
            stats.update(_ug_age([why for _env, why in rnd.rejected.values()]))
        if blob is not None and getattr(self, "dist_pusher", None) is not None:
            try:
                stats.update(self.dist_pusher.push(blob_cid, blob))      # bounded by the sealed push_wait_ms
            except Exception as exc:  # noqa: BLE001 - the mirrors never hold up a version
                logger.warning("fragment %d version %d: push to the mirrors failed: %s", p, version_new, exc)
        if self.loop_cfg.small_fleet_cohort:
            stats["cohort.min_eff"] = float(self._round_min_cohort[p])
            stats["cohort.eligible"] = float(self._round_cohort_eligible[p])
        if router_round:
            stats.update({key: float(self.metrics.get(key, 0.)) for key in
                          ("router_avg.empty_rounds", "router_avg.sub_quorum_rounds")})
            stats["router_avg.snapshots"] = float(len(admitted))
        if halt_detail:
            stats["halt_consecutive"] = float(st.halts + 1)
            if self.halt_resume is not None and st.halts + 1 >= int(self.loop_cfg.max_consecutive_halts):
                # sealed halt_resume_pubkey: this halt trips the breaker, and the record says so
                stats[_halt_resume.STAT_STOP] = 1.0
            if cand is not None:
                stats.update({k: float(v) for k, v in cand.delta.items()})
        if cand is not None and cand.halt == ZERO_UPDATE:
            stats[ZERO_UPDATE] = 1.0
            self._count(f"trunk_noop:{ZERO_UPDATE}")
        stats["config_epoch"] = float(self._frag_epoch[p])
        if self.loop_cfg.density_policy:
            stats.update(self._density[p].for_record(version_new).stats())
        # Pin success to the committed record. An admitted offer later evicted
        # by an incarnation bump never earns deadline privileges.
        compact_stats = self._compact_record_stats_active()
        timely_nodes: set[int] = set()
        if kind == KIND_UPDATE:
            for a in admitted:
                if a.env.offer_id in self._timely_offers[p]:
                    timely_nodes.add(int(a.env.node_id))
                    if not compact_stats:
                        stats[f"deadline_timely.{int(a.env.node_id)}"] = 1.0
        stats["deadline_live_total"] = float(len(self._live_roster(p, now)))
        stats["deadline_eligible"] = float(len(self._deadline_roster(p, now)))
        if not compact_stats:
            for node, (incarnation, sequence) in self._nominal_declarations.items():
                for field_name, value in (('incarnation', incarnation), ('sequence', sequence),
                                          ('tokens', self.throughput[node].nominal_tokens_per_step)):
                    stats[f'nominal_capacity.{node}.{field_name}'] = float(value)
        if self.loop_cfg.deadline_participation:
            from dataclasses import asdict
            from mesh.runtime.trunk_syncer.participation import Participation
            accepted_nodes = {a.env.node_id for a in admitted} if kind == KIND_UPDATE else set()
            for node in self.roster:
                state = copy.copy(self._participation.get((p, node), Participation()))
                state.incarnation = self.roster[node].incarnation
                state.generation = self._generations[p].get(f'{node}:{state.incarnation}', 0)
                if kind == KIND_UPDATE:
                    state.observe(version_new, timely=node in accepted_nodes and int(node) in timely_nodes,
                                  misses_to_suspend=self.loop_cfg.deadline_misses, successes_to_resume=self.loop_cfg.deadline_successes)
                if compact_stats:
                    self._participation[p, node] = state
                else:
                    for field_name, value in asdict(state).items():
                        stats[f'deadline_state.{node}.{field_name}'] = float(value)
        for key in self._frag_changed[p]:
            stats[f"config_changed.{key}"] = 1.0
        if self.loop_cfg.p1_partial and not self._router_fragment(p):
            stamp_now = self._now(None)
            next_period_s = clock.period()
            if not hasattr(self, '_p1_next_periods'):
                self._p1_next_periods = {}
            self._p1_next_periods[p, version_new] = next_period_s
            hard_s = clock.hard_close_duration(self._deadline_roster(p, stamp_now),
                                                now=stamp_now, period_s=next_period_s)
            if self._coverage_active() and float(self.loop_cfg.fixed_round_clock_s) > 0.0:
                # Under the sealed schedule a round closes on the fixed clock,
                # so that is the close a scheduled learner must capture for.
                hard_s = float(self.loop_cfg.fixed_round_clock_s)
            stats['p1.hard_s'] = hard_s
            stats['p1.close_wall'] = self._wall_clock() + hard_s
        if int(rnd.cov_m) > 0:
            from mesh.runtime.trunk_syncer import coverage as COV
            # The round that opens at version_new either continues this rotation or, when this
            # was its last round, starts the next one: sized from the learners that took part in
            # this rotation (in time or late) plus the ones admitted while it ran, and salted
            # with the digest of the record being written, which nobody could know before now.
            cap_k_cov = int(self.loop_cfg.max_cohort_per_round)
            rot_state = self._cov_rot.get(int(p))
            late_n = len(rot_state["late"]) if rot_state is not None else 0
            # A round of a multi-stratum rotation that produced no update and got fewer scheduled
            # offers than half the smallest class the controller ever plans: the plan is too thin
            # for the learners that are really there. The rotation is cut here instead of spending
            # its remaining rounds the same way. (A small round that still updates is left alone:
            # a slow fleet delivers few offers per round whatever the plan.)
            thin = (
                int(rnd.cov_m) > 1 and kind != KIND_UPDATE
                and len(rnd.cov_arrivals) < max(1, COV.MIN_CLASS // 2)
            )
            if COV.rotation_continues(int(rnd.cov_m), int(rnd.cov_rot), int(version_new)) and not thin:
                plan_next = (int(rnd.cov_m), int(rnd.cov_rot), str(rnd.cov_salt))
            else:
                took_part = (
                    len(rot_state["arrivals"] | rot_state["late"]) if rot_state is not None
                    else len(rnd.cov_arrivals)
                )
                late_only = (
                    len(rot_state["late"] - rot_state["arrivals"]) if rot_state is not None else 0
                )
                rounds_done = max(1, int(version_new) - int(rnd.cov_rot))
                if rounds_done < int(rnd.cov_m):
                    # cut short: only rounds_done of the strata have had their turn
                    took_part = math.ceil(took_part * int(rnd.cov_m) / rounds_done)
                    late_only = math.ceil(late_only * int(rnd.cov_m) / rounds_done)
                learners = [int(n) for n, m in self.roster.items() if not m.owner]
                genesis_rotation = int(rnd.cov_rot) == 0
                joined = (
                    sum(1 for n in learners if self._cov_added_at.get(n, float("inf")) > float(rnd.cov_started))
                    if int(rnd.cov_m) > 1 and not genesis_rotation else 0
                )
                plan_next = (
                    COV.next_rotation_strata(int(rnd.cov_m), took_part + joined, cap_k_cov,
                                             roster_n=len(learners), late=late_only,
                                             floor=int(getattr(self.loop_cfg, "coverage_min_strata", 0)),
                                             first_plan=genesis_rotation, replan=thin),
                    int(version_new), str(digest),
                )
                if thin:
                    stats["cov.thin"] = 1.0
                    self._count("trunk_coverage_rotation_cut")
            stats[COV.STAT_M] = float(plan_next[0])
            stats[COV.STAT_ROT] = float(plan_next[1])
            stats["cov.m_round"] = float(rnd.cov_m)
            stats["cov.rot_round"] = float(rnd.cov_rot)
            stats["cov.arrivals"] = float(len(rnd.cov_arrivals))
            stats["cov.late"] = float(late_n)
            self._cov_plan[(int(p), int(version_new))] = plan_next
            self._cov_prev[int(p)] = (int(rnd.version), int(rnd.cov_m), str(rnd.cov_salt),
                                      float(rnd.cov_started), int(rnd.cov_rot))
        record = VersionRecord(
            run_epoch=self.run_epoch, term=int(self.term), fragment_id=p, version=version_new,
            kind=kind, reason=reason, digest=digest, prev_digest=st.digest, blob_cid=blob_cid,
            contributors=self._rows(rnd, admitted, kind=kind, reason=reason, cand=cand if kind == KIND_UPDATE else None),
            stats=stats, reduction=REDUCTION, code_version=self.code_version, env_digest=self._frag_env_digest[p],
        )
        self._rounds[p] = None
        clock.close(decision, now, sync_s=service_s)
        # absences count against the ROSTER (a silent member is still expected;
        # a member in a bounded transition is excused, WP F)
        late_members = [int(n) for n in self.roster
                        if int(n) not in clock.sent and not self._transition_excused(int(n), now)]
        t_wall_close0 = time.monotonic()
        t_commit0 = time.monotonic()
        if not self._commit(st, record, blob, cand if kind == KIND_UPDATE else None, halt_detail, now=now):
            return None
        commit_s = max(0.0, time.monotonic() - t_commit0)
        t_after0 = time.monotonic()
        self._after_commit(p, st, record, halt_detail, now, late_members=late_members)
        after_s = max(0.0, time.monotonic() - t_after0)
        pt = dict(getattr(cand, "phase_timings", None) or {}) if (cand is not None and kind == KIND_UPDATE) else {}
        phase_row = {
            "fragment_id": int(p),
            "version": int(version_new),
            "kind": str(kind),
            "cohort_size": int(len(admitted)),
            "fetch_s": round(float(pt.get("fetch_s", 0.0)), 6),
            "decode_s": round(float(pt.get("decode_s", 0.0)), 6),
            "fold_s": round(float(pt.get("fold_s", 0.0)), 6),
            "merge_total_s": round(float(pt.get("merge_total_s", 0.0)), 6),
            "outer_s": round(float(pt.get("outer_s", 0.0)), 6),
            "publish_s": round(float(pt.get("publish_s", 0.0)), 6),
            "service_s": round(float(service_s), 6),
            "commit_s": round(float(commit_s), 6),
            "checkpoint_s": round(float(after_s), 6),
            "total_close_s": round(float(service_s + commit_s + after_s), 6),
        }
        self.last_close_phases[p] = phase_row
        self.close_phase_history.append(phase_row)
        return record

    # -- dynamic home fragment add / remove (failover & scale-out) -----------

    def add_fragment(
        self,
        fragment_id: int,
        state: FragmentSyncState,
        *,
        views: Mapping[str, Any] | None = None,
        since_seq: int = 0,
        now: float | None = None,
        accept_prior_terms: bool = False,
    ) -> None:
        """Dynamically add (or replace) fragment ``fragment_id`` on a running home
        without restarting the home or losing an open round."""
        p = int(fragment_id)
        if int(state.fragment_id) != p:
            raise SyncerError(f"state for fragment {state.fragment_id} keyed as {p}")
        now = self._now(now)
        window = max(1, int(self.bounds.cumulative_window))
        if state.rms_window.maxlen != window:
            state.rms_window = deque(list(state.rms_window)[-window:], maxlen=window)
        if views is not None:
            self.views[p] = dict(views)
            self._required[p] = tuple(sorted(self.views[p]))
        if state.views is None and p in self.views:
            state.views = self.views[p]
        self._states[p] = state
        if p not in self.fragments:
            self.fragments = tuple(sorted((*self.fragments, p)))
        lc = self.loop_cfg
        existing_emas = [
            float(c.step_ema)
            for fp, c in self._clocks.items()
            if fp != p and getattr(c, "closed", 0) > 0 and float(getattr(c, "step_ema", 0.0)) > 0.0
        ]
        if existing_emas:
            init_step_s = statistics.median(existing_emas)
        else:
            live_steps = [float(s) for s, _t in self._live.values() if float(s) > 0.0]
            adopted_hint = float((state.meta or {}).get("adopted_step_ema", 0.0) or 0.0)
            if live_steps:
                init_step_s = statistics.median(live_steps)
            elif adopted_hint > 0.0:
                init_step_s = adopted_hint
            else:
                init_step_s = self._clock_step_s_seed()
        self._clocks[p] = RoundClock(
            H=lc.H, tau=lc.tau, quorum_owners=self.quorum_owners, min_cohort=lc.min_cohort,
            grace_gamma=lc.grace_gamma, close_budget=lc.close_budget_value, close_margin_s=lc.close_margin_s,
            anchored_due=lc.anchored_due, slow_cap=lc.slow_cap,
            step_s_init=init_step_s, ema_alpha=lc.clock_ema_alpha,
            live_horizon_periods=lc.live_horizon_periods, clock=self._clock,
        )
        self._rounds[p] = None
        self._timely_offers[p] = set()
        self._records.setdefault(p, [])
        self._cov_rot.pop(p, None)      # whatever rotation this home ran for the fragment before is over
        adopted_plan = state.meta.pop("coverage_plan", None) if isinstance(state.meta, dict) else None
        if adopted_plan is not None and self._coverage_active():
            # The learners follow the plan the previous home stamped for this version. A home that
            # opened the adopted round without it (it holds none of the fragment's records) ran the
            # round on its own roster-ordered stratum while only the stamped class was sending:
            # the round then had too few admitted offers to close on the clock.
            self._cov_plan[(p, int(state.version))] = (
                int(adopted_plan[0]), int(adopted_plan[1]), str(adopted_plan[2]),
            )
        self._checkpoints.setdefault(p, [])
        self._generations[p] = dict((state.meta or {}).get("fragment_generations", {}))
        self._frag_seq[p] = int(since_seq)
        self._frag_cfg[p] = self.cfg
        self._frag_bounds[p] = self.bounds
        self._frag_quorum[p] = self.quorum_owners
        self._frag_min_cohort[p] = int(lc.min_cohort)
        self._frag_learner_weight[p] = float(lc.learner_weight)
        self._frag_w_full[p] = 0.0
        self._frag_epoch[p] = 0
        self._frag_env_digest[p] = self.env_digest
        self._frag_changed[p] = ()
        self._switch_guard[p] = None
        self._retry_count[p] = 0
        if lc.density_policy and p not in self._density:
            initial_dp = DensityPolicy(0, 0, self.cfg.density_at_step(0), self.cfg.sensitive_density_at_step(0))
            self._density[p] = DensityControl(initial_dp, (state.meta or {}).get("density_control"))
        if self.update_guards is not None and isinstance(state.meta, Mapping) and "update_guards_state" in state.meta:
            self.update_guards.import_state(state.meta["update_guards_state"], merge=True)
        if self.update_guards is not None:
            # the records this home replayed on top of the checkpoint while adopting: the guards' state in
            # the checkpoint is of the checkpoint's version; each replayed record brings it one version on
            for _rec in getattr(state, "_replayed_records", ()) or ():
                self.update_guards.observe_replayed_record(p, _rec)
            # sealed recorded ledger: the records of OTHER fragments the predecessor's ledger held when it
            # wrote this fragment's last record (read from the relays while adopting)
            for _g, _rec in getattr(state, "_ledger_records", ()) or ():
                self.update_guards.observe_ledger_record(_g, _rec)
            if getattr(state, "_ledger_whole", False) and getattr(self.update_guards, "recorded", None) is not None:
                self.update_guards.recorded.own_history_read = True
                self.update_guards.recorded.whole_read_cache = None
        if accept_prior_terms:
            self._failover_prior_term_version[p] = int(state.version)
        else:
            self._failover_prior_term_version.pop(p, None)
        self._newly_adopted.add(p)
        self._refresh_w_full(p)
        if self.lease is None or self.lease_lost:
            self._lease_retry_at = 0.0
            self._lease_failures = 0
            self._lease_terminal = False
        self._settle_replayed_resumes(p)
        if self._started and not state.stopped and not state.sealed:
            self._open_round(p, now)
        self._count("trunk_fragment_added")

    def has_open_offers(self, fragment_id: int) -> bool:
        """True iff ``fragment_id`` has an open round carrying admitted offers."""
        p = int(fragment_id)
        rnd = self._rounds.get(p)
        return rnd is not None and bool(rnd.admitted)

    def stage_fragment_removal(self, fragment_id: int) -> bool:
        """Stage ``fragment_id`` to detach cleanly at the next round boundary.

        Returns True if the fragment is already at a clean boundary (no admitted
        offers in an open round) and ready for immediate ``remove_fragment``, or
        False if an open round with admitted offers must finish first.
        """
        p = int(fragment_id)
        if p not in self._states:
            self._pending_removals.discard(p)
            self._newly_adopted.discard(p)
            return True
        self._pending_removals.add(p)
        return not self.has_open_offers(p)

    def unstage_fragment_removal(self, fragment_id: int) -> None:
        """Cancel a staged fragment removal (e.g. when a planned handoff times out
        before the signed home map flips, so the departing home keeps serving it)."""
        self._pending_removals.discard(int(fragment_id))

    def remove_fragment(
        self,
        fragment_id: int,
        *,
        checkpoint_first: bool = False,
        allow_abandon: bool = False,
    ) -> None:
        """Cleanly hand off / detach fragment ``fragment_id`` from this running home
        at a round boundary (leaving durable checkpoints, records, and retained
        envelopes on the relay for the adopting home).

        Refuses to abandon an open round with admitted offers unless
        ``allow_abandon=True``.
        """
        p = int(fragment_id)
        if p not in self._states:
            self._pending_removals.discard(p)
            self._newly_adopted.discard(p)
            return
        if not allow_abandon and self.has_open_offers(p):
            rnd = self._rounds.get(p)
            n_adm = len(rnd.admitted) if rnd is not None else 0
            raise SyncerError(
                f"fragment {p}: refusing to abandon open round with {n_adm} admitted offers; "
                "stage removal for round boundary"
            )
        if checkpoint_first and int(self._states[p].version) > 0:
            st = self._states[p]
            ckpt_written = False
            for _attempt in range(2):
                if self.lease is None or self.lease_lost:
                    self._lease_retry_at = 0.0
                    try:
                        self._acquire_lease(self._now(None))
                    except Exception:
                        pass
                if self.lease is not None and not self.lease_lost:
                    try:
                        ckpt_written = self._checkpoint(st) is not None
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("fragment %d: departure checkpoint attempt %d failed (%s)", p, _attempt + 1, exc)
                if ckpt_written:
                    break
                # Lease term may have rotated across dynamic home_map updates; reclaim and retry once.
                self._lease_retry_at = 0.0
                try:
                    self._acquire_lease(self._now(None))
                except Exception:
                    break
            state_of = getattr(self.transport, "checkpoint_state", None)
            need = max(0, int(self.loop_cfg.ckpt_min_replicas))
            if ckpt_written and callable(state_of):
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    try:
                        info = state_of(p, st.version) or {}
                        repl = str(info.get("replication", ""))
                        if repl in ("done", "partial", "none"):
                            break
                        if not repl and (int(info.get("replicas", 0)) >= need or str(info.get("state", "")) in ("replicated", "done")):
                            break
                    except Exception:
                        break
                    time.sleep(0.05)
        if p in self._clocks and self._clocks[p].is_open:
            self._clocks[p].abandon()
        self._pending_removals.discard(p)
        self._rounds.pop(p, None)
        self._inflight.pop(p, None)
        self._states.pop(p, None)
        self._clocks.pop(p, None)
        self._frag_seq.pop(p, None)
        self._failover_prior_term_version.pop(p, None)
        self.fragments = tuple(f for f in self.fragments if f != p)
        self._count("trunk_fragment_removed")

    def _after_commit(self, p: int, st: FragmentSyncState, record: VersionRecord, halt_detail: str, now: float,
                      *, late_members: Sequence[int] = ()) -> None:
        post_started = time.monotonic()
        lc = self.loop_cfg
        if record.kind == KIND_UPDATE and f"{RC_PIN_PREFIX}sequence" in record.stats:
            # a committed reset is idempotent by document sequence (the
            # velocity was zeroed in THIS record; never again for this sequence)
            seq = int(record.stats[f"{RC_PIN_PREFIX}sequence"])
            for cls in sorted(st.u):
                if float(record.stats.get(f"{RC_PIN_PREFIX}{cls}.reset", 0.0)) == 1.0:
                    self._rc_reset_applied[(p, cls)] = seq
                    self._count("trunk_runtime_controls_reset")
        if lc.density_policy:
            policy = DensityPolicy.from_stats(record.stats, version=record.version)
            if policy is None:
                raise SyncerError('committed record lacks required density policy')
            self._density[p].committed(policy)
            st.meta = dict(st.meta or {}, density_control=self._density[p].to_dict())
            self._persist_density()
        if lc.deadline_participation:
            from mesh.runtime.trunk_syncer.participation import Participation
            for node, row in (st.meta or {}).get('deadline_participation', {}).items():
                node = int(node)
                previous = self._participation.get((p, node), Participation())
                state = Participation(**row)
                self._participation[p, node] = state
                if previous.eligible != state.eligible:
                    self._count("trunk_deadline_resumed" if state.eligible else "trunk_deadline_suspended")
        self._count("trunk_records")
        _lc_dec = getattr(self._clocks.get(p), "last_close", None)
        logger.info("fragment %d: version %d committed kind=%s reason=%s close=%s owners=%s cohort=%s waited_s=%s "
                    "contributors=%d", p, int(record.version), record.kind, record.reason,
                    getattr(_lc_dec, "reason", None), getattr(_lc_dec, "owners", None), getattr(_lc_dec, "cohort", None),
                    (None if _lc_dec is None else round(float(_lc_dec.waited_s), 1)), len(record.contributors))
        if self.update_guards is not None:
            self.update_guards.record_commit(p, record)
        if getattr(self, "offer_capture", None) is not None: self.offer_capture.on_commit(p, record)  # guards lane hook: bounded offline capture, default off
        if record.kind == KIND_NOOP:
            self._count(f"trunk_noop:{record.reason}")
            if _halt_resume.is_resume_record(record):
                self._count("trunk_halt_resumed")
                self._alarm(f"halt_resumed:f{p}@v{record.version}")
            if record.reason == REASON_HALT:
                self._count("trunk_halts")
                self._count(f"trunk_halt:{halt_detail}")
                self._alarm(f"halt:f{p}@v{record.version}:{halt_detail}")
            if record.reason in (REASON_QUORUM, REASON_COHORT):
                self._noop_streak[p] = self._noop_streak.get(p, 0) + 1
                if self._noop_streak[p] == int(lc.noop_alarm_after):
                    self._count("trunk_noop_streak_alarms")
                    self._alarm(f"noop_streak:f{p}@v{record.version}:{record.reason}")   # alarm, never a stop
        else:
            self._noop_streak[p] = 0
        # late streaks (section 12): a live member absent from `late_alarm_after`
        # consecutive versions is out of step (accumulation alignment is the fix)
        late_set = {int(n) for n in late_members}
        for node in list(self.roster):
            key = (int(node), p)
            if int(node) in self._live_seed_exclude and int(node) not in self._live:
                continue        # a spare join slot that never started cannot be late
            if node in late_set:
                self._late_streak[key] = self._late_streak.get(key, 0) + 1
                if self._late_streak[key] == lc.late_alarm_after:
                    self._count("late_alarms")
                    self._alarm(f"late_alarm:n{node}:f{p}@v{record.version}")
            else:
                self._late_streak.pop(key, None)
        if record.kind == KIND_UPDATE:
            self._switch_guard[p] = None                 # the guard covers exactly the first post-switch UPDATE
        if st.version % lc.absolute_every == 0:
            self._checkpoint(st)
        # the version boundary: a staged config becomes active for the NEXT round
        self._frag_changed[p] = ()
        if self._apply_config(p):
            # forced checkpoint at the last old-config version: the replay suffix
            # after it is entirely new-config (review finding 7)
            self._ensure_anchor_at(st)
        if _operator_pause.is_pause_record(record):
            # sealed operator_pause: stopped by the operator, not by the breaker; the parking round refuses
            # later offers as a halted fragment's does
            self._count("trunk_operator_paused")
            self._alarm(f"operator_paused:f{p}@v{st.version}")
            logger.warning("fragment %d: PAUSED by the operator (pause seq %s) at version %d; it opens again with the "
                           "operator's resume statement for this record", p, _operator_pause.record_seq(record), st.version)
            self._rounds[p] = _Round(version=int(st.version), fragment_id=p)
        elif st.halts >= lc.max_consecutive_halts and (not st.stopped or _halt_resume.is_stop_record(record)):
            st.stopped = True                     # (a record that says it stops the fragment has set it already)
            self._count("trunk_stopped")
            self._alarm(f"circuit_breaker:f{p}@v{st.version}")
            logger.error(
                "fragment %d: circuit breaker tripped after %d consecutive halts at version %d; "
                "publishing stopped, operator action required", p, st.halts, st.version,
            )
            # parking round: later offers are recorded rejected:stopped by the FINAL record
            self._rounds[p] = _Round(version=int(st.version), fragment_id=p)
        if not st.stopped and not st.sealed and not self.lease_lost and p not in self._pending_removals:
            self._open_round(p, self._now(None))          # the next round's clock starts POST-commit
        finished = time.monotonic()
        self.metrics[f'fragment.{p}.post_commit_s'] = finished - post_started
        previous = self._cycle_finished.get(p)
        if previous is not None:
            self.metrics[f'fragment.{p}.full_cycle_s'] = finished - previous
        self._cycle_finished[p] = finished

    # -- commit (section 4.3; idempotent + reconciled, review finding 6) -----

    def _apply(self, st: FragmentSyncState, record: VersionRecord, cand: _Candidate | None) -> None:
        apply_candidate(st, record, cand)
        fid = int(record.fragment_id)
        if _halt_resume.is_resume_record(record):
            st._replayed_halt_resumes = []        # committed by this home from a statement it verified
        if record.kind == KIND_UPDATE:
            lmap = self._last_merged_version.setdefault(fid, {})
            for c in record.contributors:
                if c.disposition == ACCEPTED:
                    lmap[int(c.node_id)] = int(record.version)
        recs = self._records[fid]
        recs.append(record)
        cap = int(self.loop_cfg.max_retained_records)
        if cap > 0 and len(recs) > cap:
            del recs[:-cap]

    def _commit(self, st: FragmentSyncState, record: VersionRecord, blob: bytes | None, cand: _Candidate | None,
                halt_detail: str = "", *, now: float | None = None) -> bool:
        """Drive section 4.3's order and return True once the record is
        durably committed and the local state swapped. The EXACT record
        stays in flight across failures; a lost reply is reconciled through
        the transport's durable outcome; a conflicting committed record
        stops the fragment; a lease / term refusal, a term change under the
        transport, or MAX_COMMIT_RETRIES failures are terminal for the home
        (review finding 3): never retried forever."""
        p = int(record.fragment_id)
        now = self._now(now)
        if blob is not None and cid_of(blob) != record.blob_cid:
            raise SyncerError("blob cid mismatch at commit")
        if self.lease is None or self.lease_lost:
            return False
        view = self._transport_lease_view()
        if view and view.get("term") is not None and int(view["term"]) != int(self.lease.term):
            self._lose_lease(f"term_changed:{self.lease.term}->{int(view['term'])}", now)
            return False
        if int(record.term) != int(self.lease.term):
            self._lose_lease(f"record_term:{record.term}!={self.lease.term}", now)
            return False
        self._inflight[p] = (record, blob, cand, halt_detail)
        previous_start = self._commit_started.get(p)
        if previous_start is None or previous_start[0] != record.version:
            self._commit_started[p] = (record.version, time.monotonic())
        t = self.transport
        fine = (not getattr(t, "atomic_publish", False) and
                all(hasattr(t, name) for name in ("put_blob", "put_record", "commit_record")))
        try:
            if fine:
                if blob is not None:
                    t.put_blob(p, int(record.version), record.blob_cid, blob)          # (1) durable + verified
                self._call_with_lease(t.put_record, record, committed=False)            # (2) fsync, uncommitted
                with st.lock:                                                           # (3) durable head, then the swap
                    self._call_with_lease(t.commit_record, record)
                    self._apply(st, record, cand)
            else:
                self._call_with_lease(t.publish, record, blob)                          # blob -> record -> head (S3)
                with st.lock:
                    self._apply(st, record, cand)
        except AssertionError:
            raise                                   # a contract violation, never a transport fault to reconcile
        except Exception as exc:
            outcome = self._reconcile(p, record)
            if outcome == "committed":
                logger.warning("fragment %d version %d: reply lost (%s) but the record is committed; adopting it", p, record.version, exc)
                self._count("trunk_commit_reconciled")
                with st.lock:
                    self._apply(st, record, cand)
            elif outcome == "conflict":
                self._count("trunk_commit_conflict")
                self._inflight.pop(p, None)
                st.stopped = True
                self._rounds[p] = _Round(version=int(st.version), fragment_id=p)
                self._alarm(f"commit_conflict:f{p}@v{record.version}")
                return False
            elif "not_home" in str(exc) and p in self._pending_removals:
                logger.info("fragment %d: commit saw not_home during pending handoff; detaching cleanly", p)
                self._inflight.pop(p, None)
                self._retry_count[p] = 0
                self._handoff_cutover.add(p)
                return False
            elif _is_lease_failure(exc):
                self._count("trunk_commit_lease_refused")
                self._lose_lease(f"commit:{_lease_refusal(exc)}", now)     # re-claimed next tick; drops the in-flight record
                return False
            elif _is_permanent_refusal(exc):
                # the home will never take this record: drop it, alarm, and let the
                # round reopen (the offers are ABSENT from the next record => re-credit)
                self._count("trunk_commit_refused_permanent")
                self._inflight.pop(p, None)
                self._commit_started.pop(p, None)
                self._retry_count[p] = 0
                self._alarm(f"commit_refused:f{p}@v{record.version}:{_lease_refusal(exc)}")
                if not st.stopped and not st.sealed and self._rounds[p] is None:
                    self._open_round(p, now)
                return False
            else:
                self._retry_count[p] = self._retry_count.get(p, 0) + 1
                self._count("trunk_commit_retry")
                if self._retry_count[p] >= MAX_COMMIT_RETRIES:
                    self._lose_lease(f"commit_retries_exhausted:f{p}@v{record.version}", now)
                    return False
                logger.warning("fragment %d version %d: commit failed (%s), durable outcome %s; the identical record retries next tick", p, record.version, exc, outcome)
                return False
        self._inflight.pop(p, None)
        self._retry_count[p] = 0
        _, started = self._commit_started.pop(p)
        self.metrics[f'fragment.{p}.commit_including_retry_s'] = time.monotonic() - started
        return True

    def _reconcile(self, p: int, record: VersionRecord) -> str:
        """The durable outcome of (p, version): committed (ours) | conflict
        | uncommitted | absent | unknown."""
        t = self.transport
        vs = getattr(t, "version_state", None)
        if vs is not None:
            try:
                state = vs(p, int(record.version))
            except Exception:
                return "unknown"
            outcome = str(state.get("outcome", "unknown"))
            if outcome == "committed":
                found = str(state.get("record_hash", "") or "")
                return "committed" if (not found or found == record.hash) else "conflict"
            return outcome
        rc = getattr(t, "reconcile", None)
        if rc is not None:
            try:
                return str(rc(p, int(record.version)))
            except Exception:
                return "unknown"
        return "unknown"

    def _retry_inflight(self, p: int, now: float) -> VersionRecord | None:
        item = self._inflight.get(p)
        if item is None:
            return None
        record, blob, cand, halt_detail = item
        st = self._states[p]
        if not self._commit(st, record, blob, cand, halt_detail, now=now):
            return None
        self._after_commit(p, st, record, halt_detail, now)
        return record

    # -- FINAL (design 15.4; cross-track contract) ---------------------------

    def finalize(self, fragment_ids: Sequence[int] | None = None, now: float | None = None) -> dict[int, str]:
        """End of run: for each home fragment, close any open round as NOOP
        reason final (every disposition rejected) and publish that ONE
        record with final=True; the relay seals the fragment in the same
        durable commit; the fragment refuses every later offer (`sealed`).
        Returns the digest vector {fragment: digest}."""
        if not self._started:
            raise SyncerError("call start() first")
        now = self._now(now)
        if self.lease is None or self.lease_lost:
            raise SyncerError("lease_lost: cannot finalize without a live lease")
        out: dict[int, str] = {}
        for p in (self.fragments if fragment_ids is None else [int(x) for x in fragment_ids]):
            st = self._states[p]
            if p in self._inflight:
                if self._retry_inflight(p, now) is None:
                    raise SyncerError(f"fragment {p}: an uncommitted record is in flight; retry finalize()")
            # Sealed publication_additive.final_exact (final_export.py): the FINAL record states the remainder
            # the published state lacks and a checkpoint is written at the FINAL version.
            # (a regular fragment that never published an UPDATE has a zero remainder, and says so)
            _final_exact = bool(getattr(self, "final_exact", False)) and (
                st.publication_residual is not None or st.pub.dtype == torch.bfloat16)
            if st.sealed:
                if _final_exact and (p, int(st.version)) not in self._anchored and self._checkpoint(st) is None:
                    raise SyncerError(f"fragment {p}: the checkpoint at the FINAL version is not written; retry finalize()")
                out[p] = st.digest
                continue
            rnd = self._rounds[p] or _Round(version=int(st.version), fragment_id=p)
            clock = self._clocks[p]
            t0 = self._now(None)
            admitted = sorted(rnd.admitted.values(), key=lambda a: (a.env.node_id, a.env.incarnation, a.env.offer_id))
            stats = base_record_stats()
            stats.update({
                "final": 1.0, "owners": float(sum(1 for a in admitted if a.owner)),
                "n_admitted": float(len(admitted)), "n_rejected": float(len(rnd.rejected)),
                "n_rda": float(sum(1 for a in admitted if lane_is_nonzero(a.stats.get(CLS_RDA)))),
                "step_s_p50": self.published_step_s_p50(p, now), "step_s_measured": self.step_s_p50(p, now), "w_full": float(self.w_full),
                "waited_s": float(now - clock.opened_at) if clock.is_open else 0.0,
                "period_s": float(clock.period_s) if clock.is_open else 0.0,
                "service_s": max(0.0, self._now(None) - t0), "config_epoch": float(self._frag_epoch[p]),
            })
            if self.loop_cfg.small_fleet_cohort and p in self._round_min_cohort:
                stats["cohort.min_eff"] = float(self._round_min_cohort[p])
                stats["cohort.eligible"] = float(self._round_cohort_eligible[p])
            if self.loop_cfg.density_policy:
                stats.update(self._density[p].for_record(int(st.version) + 1).stats())
            if _final_exact:
                from mesh.runtime.trunk_syncer import final_export as _final_export
                stats.update(_final_export.final_stats(
                    st.publication_residual if st.publication_residual is not None
                    else torch.zeros(int(st.pub.numel()), dtype=torch.float32)))
            record = VersionRecord(
                run_epoch=self.run_epoch, term=int(self.term), fragment_id=p, version=int(st.version) + 1,
                kind=KIND_NOOP, reason=REASON_FINAL, digest=st.digest, prev_digest=st.digest, blob_cid="",
                contributors=self._rows(rnd, admitted, kind=KIND_NOOP, reason=REASON_FINAL, cand=None),
                stats=stats, reduction=REDUCTION, code_version=self.code_version, env_digest=self._frag_env_digest[p],
                final=True,
            )
            self._rounds[p] = None
            if clock.is_open:
                clock.abandon()
            st.sealed = True                      # no round reopens whatever the commit's fate
            if not self._commit(st, record, None, None, now=now):
                raise SyncerError(f"fragment {p}: FINAL record not yet committed (in flight); retry finalize()")
            self._count("trunk_final")
            self._count("trunk_records")
            if self.update_guards is not None:
                self.update_guards.record_commit(p, record)
            self._count(f"trunk_noop:{REASON_FINAL}")
            if _final_exact and self._checkpoint(st) is None:
                raise SyncerError(f"fragment {p}: the checkpoint at the FINAL version is not written; retry finalize()")
            out[p] = st.digest
        return out

    # -- checkpoints -------------------------------------------------------

    def _checkpoint(self, st: FragmentSyncState) -> Checkpoint | None:
        """Payloads keyed by CHECKPOINT_PAYLOAD_NAMES: "pub" = the raw bf16
        bytes of the flat Pub (the learner-absolute format, review finding
        12), "u" = state blob of the per-class velocities, "controller" =
        codec bytes. `retain_until` follows ONLY a checkpoint the transport
        accepted (replicated); a refused checkpoint is counted and alarmed,
        never retained against (review finding 10)."""
        p = int(st.fragment_id)
        with st.lock:
            pub_b = (encode_state_blob(p, {"pub": st.pub.detach().reshape(-1)})
                     if st.pub.dtype == torch.float32 else tensor_bytes(st.pub.detach().reshape(-1)))
            state_tensors = dict(st.u)
            if st.publication_residual is not None:
                state_tensors['__publication_residual'] = st.publication_residual
            u_b = encode_state_blob(p, state_tensors)
            ctl_b = self.ctl_codec.encode(st.ctl)
            meta_b = canonical_json(self._checkpoint_meta(st))
            version, digest = int(st.version), str(st.digest)
        payloads = {"pub": pub_b, "u": u_b, "controller": ctl_b, "meta": meta_b}
        ckpt = Checkpoint(
            fragment_id=p, version=version, term=int(self.term),
            run_epoch=self.run_epoch, roster_epoch=self.roster_epoch, ingest_seq=int(self._frag_seq[p]),
            pub_cid=cid_of(pub_b), u_cid=cid_of(u_b), controller_cid=cid_of(ctl_b),
            digest=digest, env_digest=self._frag_env_digest[p], meta_cid=cid_of(meta_b),
        )
        try:
            ack = self.transport.put_checkpoint(ckpt, payloads)
        except Exception as exc:
            self._count("trunk_checkpoint_failed")
            self._alarm(f"checkpoint_failed:f{p}@v{version}:{type(exc).__name__}")
            return None
        if isinstance(ack, Mapping) and str(ack.get("replication", "")) == "pending" and bool(ack.get("accepted", True)):
            # stored at the home; replicas arrive asynchronously: retention waits for them
            self._pending_ckpts[(p, version)] = self._now(None) + float(self.loop_cfg.ckpt_wait_s)
            self._count("trunk_checkpoint_pending")
        elif not self._checkpoint_durable(ack):
            self._count("trunk_checkpoint_underreplicated")
            self._alarm(f"checkpoint_underreplicated:f{p}@v{version}:{_ack_summary(ack)}")
            return None
        else:
            self._retain(p, version)
        self._checkpoints[p].append(ckpt)
        cap = int(self.loop_cfg.max_retained_records)
        if cap > 0 and len(self._checkpoints[p]) > cap:
            del self._checkpoints[p][:-cap]
        if cap > 0 and len(self.alarms) > max(cap * 4, 256):
            del self.alarms[:-max(cap * 4, 256)]
        self._anchored.add((p, version))
        self._persist_pointer(ckpt)
        self._count("trunk_checkpoints")
        return ckpt

    def checkpoint_now(self, fragment_id: int) -> Checkpoint | None:
        p = int(fragment_id)
        rnd = self._rounds.get(p)
        if rnd is not None and rnd.admitted:
            raise SyncerError('checkpoint_now requires a committed boundary; open offers are not checkpointed')
        return self._checkpoint(self._states[p])

    def _checkpoint_durable(self, ack: Any) -> bool:
        """A checkpoint counts as durable only when the transport's ack says
        accepted and reports >= ckpt_min_replicas replicas (review finding
        9). A transport without an ack (None / non-mapping) is trusted; a
        home with no peers at all (no replicas and no replica errors) is
        durable on its own store."""
        if not isinstance(ack, Mapping):
            return True
        if not bool(ack.get("accepted", True)):
            return False
        replicas = ack.get("replicas")
        if replicas is None:
            return True
        errors = list(ack.get("replica_errors", ()) or ())
        need = int(self.loop_cfg.ckpt_min_replicas)
        if int(replicas) >= need:
            return True
        return int(replicas) == 0 and not errors and need > 0 and not ack.get("peers")

    def _ensure_anchor_at(self, st: FragmentSyncState) -> None:
        key = (int(st.fragment_id), int(st.version))
        if key not in self._anchored:
            self._checkpoint(st)

    def _checkpoint_meta(self, st: FragmentSyncState) -> dict:
        """The replicated safety + configuration state of a fragment (review
        findings 7 and 10): the cumulative-bound window, the circuit-breaker
        counters and flags, and the full config-epoch history with the
        version each epoch took effect on this fragment."""
        p = int(st.fragment_id)
        return {
            "fragment_id": p, "version": int(st.version),
            "rms_window": [float(x) for x in st.rms_window], "rms_window_len": int(st.rms_window.maxlen or 0),
            "halts": int(st.halts), "stopped": bool(st.stopped), "sealed": bool(st.sealed),
            "config_epoch": int(self._frag_epoch[p]),
            "config_history": [dict(h, applied=dict(h.get("applied", {}))) for h in self._config_history],
            "switch_guard": self._switch_guard.get(p),
            "learner_weight": float(self._frag_learner_weight[p]),
            "fragment_generations": dict(self._generations[p]),
            "deadline_participation": {str(node): vars(state).copy() for (fid, node), state in self._participation.items() if fid == p},
            "nominal_declarations": {str(node): {'incarnation': seq[0], 'sequence': seq[1],
                                                  'tokens': self.throughput[node].nominal_tokens_per_step}
                                     for node, seq in self._nominal_declarations.items()},
            **({'density_control': self._density[p].to_dict()} if self.loop_cfg.density_policy else {}),
            **({'update_guards_state': self.update_guards.export_state(
                fragment_id=p, **({'live_windows_at': int(st.version)} if self.loop_cfg.guard_windows_live_only else {}))}
               if self.update_guards is not None else {}),
            # GDN2 migration stamp + fence floor persist across home checkpoints
            **({k: (st.meta or {})[k] for k in ('migration_epoch', 'gdn2_migration', 'router_previous_digest', 'p1_hard_s', 'p1_hard_version') if k in (st.meta or {})}),
            # sealed halt_resume_pubkey: the version of the halt record that stopped the fragment (absent otherwise)
            **({'halt_stop_version': int((st.meta or {})['halt_stop_version'])} if 'halt_stop_version' in (st.meta or {}) else {}),
            # sealed operator_pause: the highest pause seq the chain recorded and that record's version (absent otherwise)
            **({k: int((st.meta or {})[k]) for k in (_operator_pause.META_SEQ, _operator_pause.META_VERSION) if k in (st.meta or {})}),
        }


# --------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------

def cohort_from_record(record: VersionRecord, packets: Mapping[tuple[str, str], tuple[bytes, bytes]]) -> Cohort:
    """Rebuild the canonical cohort of an UPDATE from its accepted rows and
    the retained packets (keyed (offer_id, cls) -> (fresh, debt))."""
    envs = []
    pk: dict[tuple[str, str], tuple[bytes, bytes]] = {}
    weights: dict[str, float] = {}
    clip_scales: dict[tuple[str, str], float] = {}
    class_weights: dict[tuple[str, str], float] = {}
    router_pins: dict[str, tuple[float, float]] = {}
    for row in record.accepted():
        lanes = []
        for cls in sorted(row.per_class):
            pair = packets.get((row.offer_id, cls))
            if pair is None:
                raise ReplayError(f"version {record.version}: packets missing for ({row.offer_id!r}, {cls!r})")
            fresh, debt = bytes(pair[0]), bytes(pair[1] or b"")
            pk[(row.offer_id, cls)] = (fresh, debt)
            stats = row.per_class[cls]
            if "guard_clip_scale" in stats:
                clip_scales[(row.offer_id, cls)] = float(stats["guard_clip_scale"])
            if "guard_weight" in stats:
                class_weights[(row.offer_id, cls)] = float(stats["guard_weight"])
            if cls == "router_avg" and "guard_router_weight" in stats:
                router_pins[row.offer_id] = (float(stats.get("guard_clip_scale", 1.0)), float(stats["guard_router_weight"]))
            lanes.append(LanePacket(
                cls=cls, g_norm=stats["g_norm"], e_norm=stats["e_norm"],
                fresh_cid=cid_of(fresh), debt_cid=cid_of(debt) if debt else "",
                fresh_bytes=len(fresh), debt_bytes=len(debt),
            ))
        base_version = record.version - 1
        if "router_avg" in row.per_class:
            from mesh.runtime.trunk_syncer.router_avg import decode
            meta, _ = decode(pk[(row.offer_id, "router_avg")][0])
            base_version = int(meta["version"])
        envs.append(Envelope(
            run_epoch=record.run_epoch, term=record.term, fragment_id=record.fragment_id,
            version=base_version, node_id=row.node_id, incarnation=row.incarnation,
            offer_id=row.offer_id, c_tokens=row.c_tokens, c_steps=row.c_steps,
            base_digest=record.prev_digest, lanes=tuple(lanes),
            step_s=row.step_s, density=row.density,
            fragment_generation=row.fragment_generation,
        ))
        weights[row.offer_id] = float(row.weight)
    out_cohort = Cohort(
        fragment_id=record.fragment_id, version=record.version - 1, envelopes=sorted_envelopes(envs),
        packets=pk, weights=weights, owners=int(record.stats.get("owners", 0.0)),
    )
    if clip_scales:
        object.__setattr__(out_cohort, "clip_scales", clip_scales)
    from mesh.runtime.trunk_syncer.merge import robust_rule_from_stats
    try:
        robust_rule = robust_rule_from_stats(record.stats, sorted({c for row in record.accepted() for c in row.per_class}))
    except (KeyError, ValueError, TypeError) as exc:
        raise ReplayError(f"version {record.version}: malformed aggregation rule in the record: {exc}") from None
    if robust_rule:
        object.__setattr__(out_cohort, "robust", robust_rule)
    if class_weights:
        object.__setattr__(out_cohort, "class_weights", class_weights)
    debt_ppm = debt_cap_of_record(record, pk)
    if debt_ppm:
        object.__setattr__(out_cohort, "debt_ppm", debt_ppm)
    guard_evidence = guard_evidence_of_record(record)
    if guard_evidence:
        object.__setattr__(out_cohort, "guard_evidence", guard_evidence)
    if router_pins:
        object.__setattr__(out_cohort, "router_pins", router_pins)
    return out_cohort


def debt_cap_of_record(record: VersionRecord, packets: Mapping[tuple[str, str], tuple[bytes, bytes]]) -> dict[tuple[str, str], int]:
    """The debt-lane factors a record names (sealed update_guards.debt_weight_unattested_ppm; statistics
    `<cls>.merge.guard.debtw.<node>` = parts per million): (offer id, class) -> ppm, for the merge of a
    replay. A statistic of this name that is malformed, or that names a node which is not an accepted
    contributor with a debt lane in that class, is refused: a factor that applies to nothing is not what any
    home merged. Empty for a record of a round without the cap."""
    from mesh.control.update_guards import debt_cap_stamps_of_stats
    try:
        stamps = debt_cap_stamps_of_stats(record.stats)
    except (ValueError, TypeError) as exc:
        raise ReplayError(f"version {record.version}: {exc}") from None
    if not stamps:
        return {}
    by_node = {int(row.node_id): row for row in record.accepted()}
    out: dict[tuple[str, str], int] = {}
    for (cls_name, node), ppm in sorted(stamps.items()):
        row = by_node.get(int(node))
        pair = packets.get((row.offer_id, cls_name)) if row is not None else None
        if pair is None or not pair[1]:
            raise ReplayError(
                f"version {record.version}: debt-lane factor named for node {node} in class {cls_name!r}, which is "
                "not an accepted contributor with a debt lane in that class")
        out[(str(row.offer_id), str(cls_name))] = int(ppm)
    return out


def guard_evidence_of_record(record: VersionRecord) -> dict[str, tuple[int, float]]:
    """For each class a guarded round merged: the cohort size and weight behind `mass` as the live merge
    counted them (`<cls>.merge.n_rda`, `<cls>.merge.sum_w_rda`). The live merge of a guarded round counts
    the whole cohort before the guards for the classes that do not decode the rda lane; the record's
    accepted rows are the cohort after them, so a replay must take these two numbers from the record.
    Empty for a record of a round without guards."""
    stats = record.stats or {}
    out: dict[str, tuple[int, float]] = {}
    for key, value in stats.items():
        if not key.endswith(".merge.guard.enabled") or float(value or 0.0) != 1.0:
            continue
        cls_name = key[: -len(".merge.guard.enabled")]
        n_key, w_key = f"{cls_name}.merge.n_rda", f"{cls_name}.merge.sum_w_rda"
        if n_key in stats and w_key in stats:
            out[cls_name] = (int(stats[n_key]), float(stats[w_key]))
    return out


def record_has_guard_decisions(record: VersionRecord) -> bool:
    """Whether the update guards were attached when this record's round was merged: its replay must take
    the guards' pinned clip scales, per-class weights and evidence, which only the cohort rebuilt from
    the record carries (`cohort_from_record`)."""
    return any(key.endswith(".merge.guard.enabled") and float(value or 0.0) == 1.0
               for key, value in (record.stats or {}).items())


def decode_pub_bytes(raw: bytes, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """The checkpoint "pub" payload: raw bf16 (or fp32 for quantile router_avg)
    bytes of the flat vector (the learner-absolute format); a legacy state blob
    is accepted too."""
    raw = bytes(raw)
    try:
        _, named = decode_state_blob(raw)
        if "pub" in named:
            return named["pub"].reshape(-1).clone()
    except Exception:
        pass
    elem = torch.empty((), dtype=dtype).element_size()
    if len(raw) % elem:
        raise ReplayError(f"pub payload is not {dtype} (length {len(raw)} not divisible by {elem})")
    if dtype == torch.bfloat16:
        return torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).clone()
    return torch.frombuffer(bytearray(raw), dtype=dtype).clone()


def restore_state(checkpoint: Checkpoint, payloads: Mapping[str, bytes], *, ctl_codec: Any = None,
                  bounds: Bounds | None = None, views: Any = None, records: Sequence | None = None) -> FragmentSyncState:
    """The fragment state a checkpoint describes; every payload is verified
    against its cid and the Pub bytes against the checkpoint digest. The
    safety state (RMS window, halts, stopped, sealed) and the config history
    come from the `meta` payload, else from `records` when given."""
    codec = ctl_codec or DefaultControllerCodec()
    if isinstance(checkpoint, Mapping):
        checkpoint = Checkpoint.from_dict(checkpoint)          # S3's get_checkpoint may hand back the plain form
    p = int(checkpoint.fragment_id)

    def payload(name: str, cid: str) -> bytes:
        data = payloads.get(name)
        if data is None:
            data = payloads.get(cid)
        if data is None:
            raise ReplayError(f"checkpoint payload {name!r} ({cid}) missing")
        if cid_of(data) != cid:
            raise ReplayError(f"checkpoint payload {name!r} does not hash to its cid")
        return bytes(data)

    pub_dtype = torch.bfloat16
    if isinstance(views, Mapping) and "router_avg" in views:
        from mesh.runtime.trunk_syncer import router_avg as _router_avg
        pub_dtype = _router_avg.wire_dtype(getattr(views["router_avg"], "keys", ()))
    pub = decode_pub_bytes(payload("pub", checkpoint.pub_cid), dtype=pub_dtype)
    u_fid, us = decode_state_blob(payload("u", checkpoint.u_cid))
    if int(u_fid) != p:
        raise ReplayError(f"checkpoint {p}@{checkpoint.version}: u blob names fragment {u_fid}")
    st = FragmentSyncState(
        fragment_id=p, version=int(checkpoint.version), digest=str(checkpoint.digest),
        pub=pub, u={k: v for k, v in us.items() if k != '__publication_residual'},
        publication_residual=us.get('__publication_residual'),
        ctl=codec.decode(payload("controller", checkpoint.controller_cid)), views=views,
    )
    if pub_digest(st.pub, views) != str(checkpoint.digest):
        raise ReplayError(f"checkpoint {p}@{checkpoint.version}: Pub bytes do not match the checkpoint digest")
    if bounds is not None:
        st.rms_window = deque(maxlen=max(1, int(bounds.cumulative_window)))
    # Safety + configuration state (review findings 7, 10): from the replicated
    # meta payload when present, else reconstructed from the records' stats
    # (agg_rms per UPDATE, halt_consecutive, FINAL) when the caller supplies them.
    meta: dict = {}
    if getattr(checkpoint, "meta_cid", ""):
        raw = payloads.get("meta")
        if raw is None:
            raw = payloads.get(checkpoint.meta_cid)
        if raw is None:
            raise ReplayError(f"checkpoint {p}@{checkpoint.version}: missing required meta payload")
        if raw is not None:
            if cid_of(raw) != checkpoint.meta_cid:
                raise ReplayError(f"checkpoint {p}@{checkpoint.version}: meta payload does not hash to its cid")
            try:
                meta = json.loads(bytes(raw).decode("utf-8")) or {}
            except ValueError as exc:
                raise ReplayError(f"checkpoint {p}@{checkpoint.version}: meta payload unreadable: {exc}") from exc
    if meta:
        window_len = int(meta.get("rms_window_len") or (st.rms_window.maxlen or 24))
        st.rms_window = deque([float(x) for x in meta.get("rms_window", [])][-window_len:], maxlen=window_len)
        st.halts = int(meta.get("halts", 0))
        st.stopped = bool(meta.get("stopped", False))
        st.sealed = bool(meta.get("sealed", False))
    elif records:
        reconstruct_safety_state(st, records)
    st.meta = meta
    return st


def reconstruct_safety_state(st: FragmentSyncState, records: Sequence) -> None:
    """Rebuild the cumulative-bound window and the circuit-breaker state of
    a fragment from the records at or below its version (their stats carry
    agg_rms per UPDATE, halt_consecutive per halt, final on the seal)."""
    rows = sorted(
        (VersionRecord.from_dict(r) if isinstance(r, Mapping) else r for r in records),
        key=lambda r: int(r.version),
    )
    rows = [r for r in rows if int(r.fragment_id) == int(st.fragment_id) and int(r.version) <= int(st.version)]
    window: list[float] = []
    halts = 0
    sealed = False
    stop_version: int | None = None
    marked = False
    for r in rows:
        if r.kind == KIND_UPDATE:
            window.append(float(r.stats.get("agg_rms", 0.0)))
            halts = 0
        elif r.reason == REASON_HALT:
            halts = int(r.stats.get("halt_consecutive", halts + 1))
            if _halt_resume.is_stop_record(r):
                stop_version, marked = int(r.version), True
                _op_seq = _operator_pause.record_seq(r)
                if _op_seq is not None:
                    st.meta = dict(st.meta or {})
                    st.meta[_operator_pause.META_SEQ] = max(int(st.meta.get(_operator_pause.META_SEQ, 0)), int(_op_seq))
                    st.meta[_operator_pause.META_VERSION] = int(r.version)
        elif _halt_resume.is_resume_record(r):
            halts, stop_version, marked = 0, None, True
        if bool(getattr(r, "final", False)):
            sealed = True
    maxlen = st.rms_window.maxlen or 24
    st.rms_window = deque(window[-maxlen:], maxlen=maxlen)
    st.halts = halts
    st.sealed = sealed
    if marked:                                    # records of a run that seals halt_resume_pubkey
        st.stopped = stop_version is not None
        st.meta = {k: v for k, v in dict(st.meta or {}).items() if k != "halt_stop_version"}
        if stop_version is not None:
            st.meta["halt_stop_version"] = stop_version


def _exact_mode_of_record(rec: Any) -> str:
    """The blob form a record was published in (sealed exact_publication): a replay must rebuild
    the same bytes, whatever this process's own setting is."""
    stats = getattr(rec, "stats", None) or {}
    if float(stats.get("pub.xadd", 0.0) or 0.0) == 1.0:
        from mesh.runtime.trunk_syncer import pub_additive as _pa
        # sealed publication_additive: the record names the rule it was built by, and how much of the carried
        # remainder its version released (publish.py, the remainder budget): a replay rebuilds exactly that
        _raw_shift = float(stats.get("pub.xadd_remainder_shift", 0.0) or 0.0)
        if not _raw_shift.is_integer() or not 0 <= int(_raw_shift) <= 17:
            # as the checkers read it (independent_oracle.remainder_shift_of_record): 1.5 is not shift 1
            raise ValueError(f"pub.xadd_remainder_shift must be a whole number 0..17, the record says {_raw_shift!r}")
        _shift = int(_raw_shift)
        return _pa.mode_of_record_stats(stats) + (f"+r{_shift}" if _shift else "+r0")
    if float(stats.get("pub.xgrid", 0.0) or 0.0) == 1.0:
        from mesh.runtime.trunk_syncer import pub_grid as _pg
        return _pg.mode_of_record_stats(stats)   # sealed publication_grid: the record names the grid it was rounded to
    if float(stats.get("pub.xdirect", 0.0) or 0.0) == 1.0:
        return "direct"                    # sealed publication_direct: the record's Pub' was rounded directly
    mode = "force" if float(stats.get("pub.xdelta", 0.0) or 0.0) == 1.0 else "off"
    if float(stats.get("pub.router_avg.gate_bf16", stats.get("router_avg.gate_bf16", 0.0)) or 0.0) == 1.0:
        mode += "+g16"                     # sealed router_gate_bf16: the record's router gates were published as bf16 values
    if float(stats.get("pub.router_avg.xadd", 0.0) or 0.0) == 1.0:
        from mesh.runtime.trunk_syncer import pub_additive as _pa
        mode += "+ra=" + _pa.mode_of_record_stats(stats, prefix="pub.router_avg.")   # sealed router_additive
    return mode


def sealed_publication_of(syncer: Any) -> str:
    """The publication mode a home's engine was configured with from the verified run object (the
    appliers of the sealed publication keys set it before the home serves or adopts anything). With the
    router's additive rule sealed (router_additive) it ends in "+ra=<rule>", as the mode of a router record
    that names the rule does (_exact_mode_of_record)."""
    engine = getattr(syncer, "engine", None)
    router_rule = str(getattr(engine, "router_additive", "") or "")
    return str(getattr(engine, "exact_publication", "") or "") + (f"+ra={router_rule}" if router_rule else "")


def record_mode_refusal(sealed_mode: str | None, rec: Any) -> str:
    """"" when the publication mode a regular fragment's UPDATE record names is the one this home's run
    sealed, else why not. ``sealed_mode``: the engine's ``exact_publication`` of a home configured from the
    verified run object ("", "off", "auto", "direct", "direct_fb", "grid:...", "add:..."); None: the caller
    holds no sealed setting and nothing is judged (a replay outside a home). It may end in "+ra=<rule>": the
    additive rule the run sealed for its ROUTER fragment (router_additive). A router fragment's UPDATE record
    must name exactly that rule, or none when the run sealed none.

    The mode decides what a version publishes and what stays in the home's remainder. A successor that
    adopted whatever mode a record names would adopt the remainder of a mode the run never sealed: an
    additive or grid mode with other parameters, an additive record on a run without the key, a record
    without it on a run with the key. (Whether a version went out as an exact delta or as the standard
    blob, under the sealed size rules, is the record's to say: the published state is the same.)"""
    if sealed_mode is None:
        return ""
    stats = getattr(rec, "stats", None) or {}
    sealed, _, sealed_router = str(sealed_mode or "").partition("+ra=")
    named_router = float(stats.get("pub.router_avg.xadd", 0.0) or 0.0) == 1.0
    if named_router or any(str(cls) == "router_avg" for c in getattr(rec, "contributors", ()) for cls in (getattr(c, "per_class", None) or {})):
        # a router fragment: its own sealed keys. The additive rule of its gate weights decides what a version
        # publishes and what stays in the home's remainder, so it is the sealed run object's to say as well.
        try:
            named = _exact_mode_of_record(rec).partition("+ra=")[2] if named_router else ""
        except (KeyError, ValueError) as exc:    # a record that names the rule without its parameters
            return f"the record's router additive rule cannot be read: {exc}"
        if named == sealed_router:
            return ""
        return (f"the record names the router additive rule {named or 'none'!r}; "
                f"this run sealed {sealed_router or 'none'!r}")
    from mesh.runtime.trunk_syncer import pub_additive as _pa
    from mesh.runtime.trunk_syncer import pub_grid as _pg

    try:
        named = _exact_mode_of_record(rec)
    except ValueError as exc:                    # a remainder shift that is no whole number 0..17
        return str(exc)
    if _pa.is_mode(named):
        from mesh.runtime.trunk_syncer.publish import split_remainder_shift as _split_shift
        named = _split_shift(named)[0]           # how much of the remainder a version released is not the rule
    if _pa.is_mode(named) or _pa.is_mode(sealed):
        return "" if named == sealed else f"the record names {named!r}; this run sealed {sealed or 'no additive publication'!r}"
    is_grid = lambda m: isinstance(m, str) and m.startswith("grid:")   # noqa: E731
    if is_grid(named) or is_grid(sealed):
        if named == sealed or (is_grid(sealed) and float(stats.get("pub.xfallback", 0.0) or 0.0) == 1.0):
            return ""
        return f"the record names {named!r}; this run sealed {sealed or 'no publication grid'!r}"
    if named == "direct" and sealed not in ("direct", "direct_fb"):
        return f"the record names direct rounding; this run sealed {sealed or 'no direct rounding'!r}"
    if sealed in ("direct", "direct_fb") and named != "direct" \
            and not (sealed == "direct_fb" and float(stats.get("pub.xfallback", 0.0) or 0.0) == 1.0):
        return f"this run sealed direct rounding; the record names {named!r}"
    return ""


def replayed_blob_matches_record(blob: bytes, rec: Any) -> bool:
    """Whether the blob a replay rebuilt is the one the record published. A replay never compresses
    (zstd bytes differ between library versions): for a record published through zstd
    (``pub.z``, sealed publication_zstd_level) the rebuilt blob is the one INSIDE the container and
    is compared with the content id the record carries for it; a record that says it was compressed
    and does not carry that id matches nothing."""
    stats = getattr(rec, "stats", None) or {}
    if float(stats.get("pub.z", 0.0) or 0.0) > 0.0:
        from mesh.runtime.trunk_syncer import zblob as _zb
        inner = _zb.inner_cid_of_stats(stats)
        return inner is not None and cid_of(blob) == inner
    return cid_of(blob) == rec.blob_cid


def replay(
    checkpoint: Checkpoint,
    payloads: Mapping[str, bytes],
    records: Sequence[VersionRecord],
    packets: Mapping[tuple[str, str], tuple[bytes, bytes]],
    *,
    engine: SyncerEngine | None = None,
    cfg: Any = None,
    bounds: Bounds | None = None,
    views: Mapping[str, Any] | None = None,
    ctl_codec: Any = None,
    merge_fn: Callable | None = None,
    outer_fn: Callable | None = None,
    publish_fn: Callable | None = None,
    install_fn: Callable | None = None,
    config_history: Sequence[Mapping] | None = None,
    sealed_publication: str | None = None,
) -> FragmentSyncState:
    """Checkpoint + records + packets -> the identical state, by re-running
    the same merge/outer/publish calls in the same canonical order and
    checking every UPDATE's digest and blob cid against its record. Records
    at or below the checkpoint version are ignored; a gap, a digest chain
    break or a mismatch raises ReplayError. The cumulative rms window is
    NOT part of the checkpoint: replay rebuilds it from the records it
    applies (a halt that depended on the pre-checkpoint window is a NOOP
    record and is replayed as recorded, never recomputed)."""
    if engine is None:
        if bounds is None:
            raise ReplayError("replay needs an engine or bounds")
        engine = SyncerEngine(
            cfg=cfg, bounds=bounds, merge_fn=merge_fn, outer_fn=outer_fn, publish_fn=publish_fn, install_fn=install_fn,
        )
    if isinstance(checkpoint, Mapping):
        checkpoint = Checkpoint.from_dict(checkpoint)
    records = [VersionRecord.from_dict(r) if isinstance(r, Mapping) else r for r in records]
    st = restore_state(checkpoint, payloads, ctl_codec=ctl_codec, bounds=engine.bounds, views=views, records=records)
    p = int(checkpoint.fragment_id)
    # Config selection per record (review finding 7): the history from the
    # caller, else the checkpoint's meta; each record's config_epoch picks
    # the (cfg, bounds) in force when it was produced.
    history = list(config_history) if config_history is not None else list((st.meta or {}).get("config_history", []))
    by_epoch: dict[int, tuple[Any, Bounds]] = {}

    def cfg_for(epoch: int) -> tuple[Any, Bounds]:
        if epoch not in by_epoch:
            by_epoch[epoch] = config_at_epoch(engine.cfg, engine.bounds, history, epoch) if history else (engine.cfg, engine.bounds)
        return by_epoch[epoch]

    for rec in sorted(records, key=lambda r: int(r.version)):
        if int(rec.fragment_id) != p:
            raise ReplayError(f"record for fragment {rec.fragment_id} in a replay of {p}")
        if int(rec.run_epoch) != int(checkpoint.run_epoch):
            raise ReplayError(f"record run_epoch {rec.run_epoch} != checkpoint run_epoch {checkpoint.run_epoch}")
        if int(rec.version) <= st.version:
            continue
        if int(rec.version) != st.version + 1:
            raise ReplayError(f"fragment {p}: record gap at version {rec.version} (state at {st.version})")
        if rec.prev_digest != st.digest:
            raise ReplayError(f"fragment {p} version {rec.version}: prev_digest chain break")
        if rec.is_noop:
            apply_candidate(st, rec, None)
            continue
        cohort = cohort_from_record(rec, packets)
        w_full = float(rec.stats["w_full"]) if "w_full" in rec.stats else None
        cfg_v, bounds_v = cfg_for(int(rec.stats.get("config_epoch", 0.0)))
        if "cohort.min_eff" in rec.stats:  # emitted only by the enabled feature
            cfg_v = dc_replace(cfg_v, min_cohort=int(rec.stats["cohort.min_eff"]))
        if 'capture_density.rda' in rec.stats:
            density = DensityPolicy(0, 0, rec.stats['capture_density.rda'], rec.stats['capture_density.avg'])
            cfg_v = dc_replace(cfg_v, density_schedule=f'0:{density.rda}', sensitive_density=density.avg)
        # Records predating D5 used the gated default, regardless of replay env.
        cfg_v = _with_changes(cfg_v, {"outer_momentum_rule": (
            "force_apply_0.9_capped" if rec.stats.get("outer_momentum_rule", 0.0) == 1.0 else "gated")})
        # The arithmetic the record was produced with, whatever this process was configured with.
        cfg_v = _with_changes(cfg_v, {"outer_arithmetic": int(rec.stats.get("outer_arithmetic", 0.0) or 0)})
        scale = float(rec.stats.get("switch_guard_scale", 1.0) or 1.0)
        # the operator override the record was produced under (runtime_controls pins)
        rc_controls = controls_from_record_stats(rec.stats)
        rc_sequence = int(rec.stats.get(f"{RC_PIN_PREFIX}sequence", 0.0) or 0)
        if "persist_half_life" in rec.stats:
            # telemetry only: rebuild the persistence state with the half-life the record was produced under
            engine.persist_half_life = float(rec.stats["persist_half_life"])
        _mode_why = record_mode_refusal(sealed_publication, rec)
        if _mode_why:
            raise ReplayError(f"fragment {p} version {rec.version}: publication mode not sealed ({_mode_why})")
        cand = engine.compute(st, cohort, version=int(rec.version), views=views, w_full=w_full, cfg=cfg_v, bounds=bounds_v,
                              step_scale=scale, controls=rc_controls, controls_sequence=rc_sequence,
                              exact_publication=_exact_mode_of_record(rec), zstd_level=0)
        if cand.halt is not None:
            raise ReplayError(f"fragment {p} version {rec.version}: replay halted ({cand.halt}) on a recorded UPDATE")
        blob = bytes(cand.publication.blob)
        if not replayed_blob_matches_record(blob, rec):
            raise ReplayError(f"fragment {p} version {rec.version}: blob cid mismatch")
        if str(cand.publication.digest) != rec.digest:
            raise ReplayError(f"fragment {p} version {rec.version}: digest mismatch")
        apply_candidate(st, rec, cand)
    return st


def _pull_envelopes_bounded(
    transport: Any,
    fragment_ids: Sequence[int],
    cursor: int,
    *,
    max_envelopes: int = 64,
    max_bytes: int = 32 * 1024 * 1024,
) -> list[tuple[int, Envelope, Mapping[tuple[str, str], bytes]]]:
    """Pull ONE bounded page of envelopes from ``transport`` without materializing
    the entire retained backlog in memory."""
    try:
        return list(transport.pull_envelopes(
            fragment_ids, cursor, max_envelopes=int(max_envelopes), max_bytes=int(max_bytes),
        ))
    except TypeError:
        return list(transport.pull_envelopes(fragment_ids, cursor))


def replay_streaming_from_state(
    st: FragmentSyncState,
    records: Sequence[VersionRecord],
    transport: Any,
    *,
    fragment_id: int | None = None,
    run_epoch: int | None = None,
    start_cursor: int = 0,
    engine: SyncerEngine | None = None,
    cfg: Any = None,
    bounds: Bounds | None = None,
    views: Mapping[str, Any] | None = None,
    merge_fn: Callable | None = None,
    outer_fn: Callable | None = None,
    publish_fn: Callable | None = None,
    install_fn: Callable | None = None,
    config_history: Sequence[Mapping] | None = None,
    max_page_envelopes: int = 64,
    max_page_bytes: int = 32 * 1024 * 1024,
    sealed_publication: str | None = None,
) -> FragmentSyncState:
    """Memory-bounded streaming replay from an arbitrary verified base state
    (either a restored checkpoint or genesis state at version 0)."""
    from mesh.runtime.trunk_syncer.merge import IncrementalRoundAccumulator

    if engine is None:
        if bounds is None:
            raise ReplayError("replay_streaming_from_state needs an engine or bounds")
        engine = SyncerEngine(
            cfg=cfg, bounds=bounds, merge_fn=merge_fn, outer_fn=outer_fn,
            publish_fn=publish_fn, install_fn=install_fn,
        )
    records = [VersionRecord.from_dict(r) if isinstance(r, Mapping) else r for r in records]
    p = int(st.fragment_id if fragment_id is None else fragment_id)
    history = list(config_history) if config_history is not None else list((st.meta or {}).get("config_history", []))
    by_epoch: dict[int, tuple[Any, Bounds]] = {}

    def cfg_for(epoch: int) -> tuple[Any, Bounds]:
        if epoch not in by_epoch:
            by_epoch[epoch] = config_at_epoch(engine.cfg, engine.bounds, history, epoch) if history else (engine.cfg, engine.bounds)
        return by_epoch[epoch]

    router_fragment = bool(views and "router_avg" in views)
    replay_cursor = max(0, int(start_cursor))
    blob_fetcher = getattr(transport, "fetch_blob", None)
    use_fetcher = blob_fetcher if callable(blob_fetcher) else None

    for rec in sorted(records, key=lambda r: int(r.version)):
        if int(rec.fragment_id) != p:
            raise ReplayError(f"record for fragment {rec.fragment_id} in a replay of {p}")
        if run_epoch is not None and int(rec.run_epoch) != int(run_epoch):
            raise ReplayError(f"record run_epoch {rec.run_epoch} != expected run_epoch {run_epoch}")
        if int(rec.version) <= st.version:
            continue
        if int(rec.version) != st.version + 1:
            raise ReplayError(f"fragment {p}: record gap at version {rec.version} (state at {st.version})")
        if rec.prev_digest != st.digest:
            raise ReplayError(f"fragment {p} version {rec.version}: prev_digest chain break")
        if rec.is_noop:
            apply_candidate(st, rec, None)
            continue

        w_full = float(rec.stats["w_full"]) if "w_full" in rec.stats else None
        cfg_v, bounds_v = cfg_for(int(rec.stats.get("config_epoch", 0.0)))
        if "cohort.min_eff" in rec.stats:
            cfg_v = dc_replace(cfg_v, min_cohort=int(rec.stats["cohort.min_eff"]))
        if "capture_density.rda" in rec.stats:
            density = DensityPolicy(0, 0, rec.stats["capture_density.rda"], rec.stats["capture_density.avg"])
            cfg_v = dc_replace(cfg_v, density_schedule=f"0:{density.rda}", sensitive_density=density.avg)
        cfg_v = _with_changes(cfg_v, {"outer_momentum_rule": (
            "force_apply_0.9_capped" if rec.stats.get("outer_momentum_rule", 0.0) == 1.0 else "gated")})
        # The arithmetic the record was produced with, whatever this process was configured with.
        cfg_v = _with_changes(cfg_v, {"outer_arithmetic": int(rec.stats.get("outer_arithmetic", 0.0) or 0)})
        scale = float(rec.stats.get("switch_guard_scale", 1.0) or 1.0)
        rc_controls = controls_from_record_stats(rec.stats)
        rc_sequence = int(rec.stats.get(f"{RC_PIN_PREFIX}sequence", 0.0) or 0)
        if "persist_half_life" in rec.stats:
            engine.persist_half_life = float(rec.stats["persist_half_life"])

        accepted_contribs = rec.accepted()
        wanted_by_oid = {str(c.offer_id): c for c in accepted_contribs}
        remaining = set(wanted_by_oid)
        target_offer_version = int(rec.version) - 1
        # A guarded round is replayed from the cohort rebuilt from its record (the clipped norms, the clip
        # scales, the per-class weights and the evidence the guards pinned): the incremental accumulator
        # folds the envelopes as the learners sent them and would rebuild another blob.
        use_streaming_acc = (views is not None and not router_fragment and engine._merge is None
                             and not record_has_guard_decisions(rec))

        if use_streaming_acc:
            acc = IncrementalRoundAccumulator(
                p, target_offer_version, cfg_v, views, blob_fetcher=use_fetcher,
            )
            try:
                matched_envs: list[Envelope] = []
                weights_map: dict[str, float] = {}
                # What update guards did to an accepted offer is part of the round: the record
                # carries the norm-clip scale and the per-class weight per (offer, class), and the
                # merge must see them exactly as the packet-table replay (cohort_from_record) does.
                clip_scales: dict[tuple[str, str], float] = {}
                class_weights: dict[tuple[str, str], float] = {}
                for _c in accepted_contribs:
                    for _cls, _pc in _c.per_class.items():
                        if "guard_clip_scale" in _pc:
                            clip_scales[(str(_c.offer_id), str(_cls))] = float(_pc["guard_clip_scale"])
                        if "guard_weight" in _pc:
                            class_weights[(str(_c.offer_id), str(_cls))] = float(_pc["guard_weight"])
                cursor = replay_cursor
                wrapped = False
                first_future_seq: int | None = None
                while remaining:
                    items = _pull_envelopes_bounded(
                        transport, [p], cursor,
                        max_envelopes=max_page_envelopes, max_bytes=max_page_bytes,
                    )
                    if not items:
                        if cursor > 0 and not wrapped:
                            cursor = 0
                            wrapped = True
                            continue
                        break
                    max_seq = cursor
                    for seq, env, pkts in items:
                        iseq = int(seq)
                        max_seq = max(max_seq, iseq)
                        if int(env.version) > target_offer_version:
                            if first_future_seq is None or iseq < first_future_seq:
                                first_future_seq = iseq
                        oid = str(env.offer_id)
                        if oid not in remaining:
                            continue
                        contrib = wanted_by_oid[oid]
                        w = float(contrib.weight)
                        for lane in env.lanes:
                            acc_cls = acc.classes.get(lane.cls)
                            if acc_cls is not None:
                                fb = bytes(pkts.get((lane.cls, LANE_FRESH), b""))
                                db = bytes(pkts.get((lane.cls, LANE_DEBT), b""))
                                acc_cls.fold_bytes(env, lane, w, fb, db)
                        if any(k[0] == oid for k in clip_scales) or any(k[0] == oid for k in class_weights):
                            # A guarded row records the lane norms AFTER the clip; the merge reads them
                            # from the envelope (as cohort_from_record rebuilds it), not the relay's copy.
                            env = dc_replace(env, lanes=tuple(
                                dc_replace(ln, g_norm=float(contrib.per_class[ln.cls]["g_norm"]),
                                           e_norm=float(contrib.per_class[ln.cls]["e_norm"]))
                                if ln.cls in contrib.per_class else ln
                                for ln in env.lanes
                            ))
                        matched_envs.append(env)
                        weights_map[oid] = w
                        remaining.discard(oid)
                    if max_seq <= cursor:
                        if cursor > 0 and not wrapped:
                            cursor = 0
                            wrapped = True
                            continue
                        break
                    cursor = max_seq
                if remaining:
                    raise ReplayError(f"fragment {p} version {rec.version}: streaming replay missing {len(remaining)} offers")
                if not wrapped:
                    replay_cursor = (first_future_seq - 1) if first_future_seq is not None else cursor
                envs_sorted = sorted_envelopes(matched_envs)
                from mesh.runtime.trunk_syncer.merge import robust_rule_from_stats
                try:
                    robust_rule = robust_rule_from_stats(rec.stats, sorted(acc.classes))
                except (KeyError, ValueError, TypeError) as exc:
                    raise ReplayError(f"fragment {p} version {rec.version}: malformed aggregation rule in the record: {exc}") from None
                premerged = acc.finalize_merges(
                    envs_sorted, weights_map, w_full=float(w_full or 0.0), cfg=cfg_v,
                    replay_clip_scales=clip_scales or None, replay_class_weights=class_weights or None,
                    replay_robust=robust_rule or None,
                )
                _mode_why = record_mode_refusal(sealed_publication, rec)
                if _mode_why:
                    raise ReplayError(f"fragment {p} version {rec.version}: publication mode not sealed ({_mode_why})")
                cand = engine.compute(
                    st, None, version=int(rec.version), views=views, w_full=w_full, cfg=cfg_v, bounds=bounds_v,
                    step_scale=scale, controls=rc_controls, controls_sequence=rc_sequence, premerged=premerged,
                    exact_publication=_exact_mode_of_record(rec), zstd_level=0,
                )
            finally:
                acc.close()
        else:
            # Router fragments or custom merge_fn: load ONLY the wanted offers for this single record in bounded pages.
            round_packets: dict[tuple[str, str], tuple[bytes, bytes]] = {}
            cursor = replay_cursor
            wrapped = False
            first_future_seq = None
            while remaining:
                items = _pull_envelopes_bounded(
                    transport, [p], cursor,
                    max_envelopes=max_page_envelopes, max_bytes=max_page_bytes,
                )
                if not items:
                    if cursor > 0 and not wrapped:
                        cursor = 0
                        wrapped = True
                        continue
                    break
                max_seq = cursor
                for seq, env, pkts in items:
                    iseq = int(seq)
                    max_seq = max(max_seq, iseq)
                    if int(env.version) > target_offer_version:
                        if first_future_seq is None or iseq < first_future_seq:
                            first_future_seq = iseq
                    oid = str(env.offer_id)
                    if oid not in remaining:
                        continue
                    for lane in env.lanes:
                        round_packets[(oid, lane.cls)] = (
                            bytes(pkts[(lane.cls, LANE_FRESH)]),
                            bytes(pkts.get((lane.cls, LANE_DEBT), b"")),
                        )
                    remaining.discard(oid)
                if max_seq <= cursor:
                    if cursor > 0 and not wrapped:
                        cursor = 0
                        wrapped = True
                        continue
                    break
                cursor = max_seq
            if remaining:
                raise ReplayError(f"fragment {p} version {rec.version}: streaming replay missing {len(remaining)} offers")
            if not wrapped:
                replay_cursor = (first_future_seq - 1) if first_future_seq is not None else cursor
            _mode_why = record_mode_refusal(sealed_publication, rec)
            if _mode_why:
                raise ReplayError(f"fragment {p} version {rec.version}: publication mode not sealed ({_mode_why})")
            cohort = cohort_from_record(rec, round_packets)
            cand = engine.compute(
                st, cohort, version=int(rec.version), views=views, w_full=w_full, cfg=cfg_v, bounds=bounds_v,
                step_scale=scale, controls=rc_controls, controls_sequence=rc_sequence,
                exact_publication=_exact_mode_of_record(rec), zstd_level=0,
            )
        if cand.halt is not None:
            raise ReplayError(f"fragment {p} version {rec.version}: replay halted ({cand.halt}) on a recorded UPDATE")
        blob = bytes(cand.publication.blob)
        if not replayed_blob_matches_record(blob, rec):
            raise ReplayError(f"fragment {p} version {rec.version}: blob cid mismatch")
        if str(cand.publication.digest) != rec.digest:
            raise ReplayError(f"fragment {p} version {rec.version}: digest mismatch")
        apply_candidate(st, rec, cand)
    # the records replayed on top of the base state, for the update guards of the home that will hold this
    # state (they bring their own state up to these records); not part of the state, never persisted
    st._replayed_records = [rec for rec in records if int(rec.version) <= int(st.version)]
    return st


def replay_streaming(
    checkpoint: Checkpoint,
    payloads: Mapping[str, bytes],
    records: Sequence[VersionRecord],
    transport: Any,
    *,
    fragment_id: int | None = None,
    engine: SyncerEngine | None = None,
    cfg: Any = None,
    bounds: Bounds | None = None,
    views: Mapping[str, Any] | None = None,
    ctl_codec: Any = None,
    merge_fn: Callable | None = None,
    outer_fn: Callable | None = None,
    publish_fn: Callable | None = None,
    install_fn: Callable | None = None,
    config_history: Sequence[Mapping] | None = None,
    max_page_envelopes: int = 64,
    max_page_bytes: int = 32 * 1024 * 1024,
    sealed_publication: str | None = None,
) -> FragmentSyncState:
    """Memory-bounded streaming replay (Item 6): replays committed records from
    ``checkpoint`` by streaming retained envelopes from ``transport`` in bounded
    pages and folding each wanted offer immediately (discarding raw packet bytes
    per page) instead of loading all retained packets into RAM at once.

    Still verifies every UPDATE's blob CID and state digest fail-closed (raises
    ``ReplayError`` on any mismatch).
    """
    if engine is None:
        if bounds is None:
            raise ReplayError("replay_streaming needs an engine or bounds")
        engine = SyncerEngine(
            cfg=cfg, bounds=bounds, merge_fn=merge_fn, outer_fn=outer_fn,
            publish_fn=publish_fn, install_fn=install_fn,
        )
    if isinstance(checkpoint, Mapping):
        checkpoint = Checkpoint.from_dict(checkpoint)
    records = [VersionRecord.from_dict(r) if isinstance(r, Mapping) else r for r in records]
    st = restore_state(checkpoint, payloads, ctl_codec=ctl_codec, bounds=engine.bounds, views=views, records=records)
    p = int(checkpoint.fragment_id if fragment_id is None else fragment_id)
    start_cursor = max(0, int(getattr(checkpoint, "ingest_seq", 0)) - 1) if int(getattr(checkpoint, "ingest_seq", 0)) > 0 else 0
    return replay_streaming_from_state(
        st,
        records,
        transport,
        fragment_id=p,
        run_epoch=int(checkpoint.run_epoch),
        start_cursor=start_cursor,
        engine=engine,
        views=views,
        config_history=config_history,
        max_page_envelopes=max_page_envelopes,
        max_page_bytes=max_page_bytes,
        sealed_publication=sealed_publication,
    )


def prepare_adopt_fragment_from_transport(
    syncer: TrunkSyncer,
    fragment_id: int,
    *,
    views: Mapping[str, Any] | None = None,
    genesis_state: FragmentSyncState | None = None,
) -> tuple[FragmentSyncState, int]:
    """Replay ``fragment_id`` from durable relay state using memory-bounded
    streaming replay WITHOUT mutating ``syncer`` (safe to run outside the home lock).

    Checks relay head version fail-closed so an adopting home never starts from
    stale genesis state when the fragment has already committed versions (e.g.,
    while a departing home is finishing its boundary round and checkpoint).
    """
    p = int(fragment_id)
    transport = syncer.transport
    head = None
    inspector = getattr(transport, "bootstrap_head_info", None) or getattr(transport, "head_info", None)
    if callable(inspector):
        try:
            head = inspector(p)
        except Exception:
            head = None
    found = None
    refused = ""
    get_ckpt = getattr(transport, "get_checkpoint", None)
    if callable(get_ckpt):
        try:
            found = get_ckpt(p)
        except Exception as exc:
            # A checkpoint no registered home signed (the transport's verdict) is never
            # loaded. The fragment is then adopted the way it is without a checkpoint:
            # every committed record replayed from genesis, which must reach the relay
            # head below, or the adoption fails with an error that names the refusal.
            from mesh.runtime.backbone.trunk_transport import CheckpointNotAuthentic

            if not isinstance(exc, CheckpointNotAuthentic):
                raise
            refused = f"; the relay's checkpoint was REFUSED as not authentic ({exc.reason})"
            syncer._alarm(f"checkpoint_refused_not_authentic:f{p}:{exc.reason}")
            found = None
    poll_recs = getattr(transport, "poll_records", None)

    def _poll_records_meta(since_v: int) -> list[Any]:
        if not callable(poll_recs):
            return []
        try:
            items = poll_recs(p, int(since_v), include_blobs=False)
        except TypeError:
            items = poll_recs(p, int(since_v))
        return [rec for rec, _blob in items]

    records: list[Any] = []
    if found is not None:
        ckpt, payloads = found
        records = _poll_records_meta(int(ckpt.version))
        st = replay_streaming(
            ckpt, payloads, records, transport,
            fragment_id=p,
            cfg=syncer.cfg, bounds=syncer.bounds, views=views or syncer.views.get(p),
            sealed_publication=sealed_publication_of(syncer),
        )
        # Start ingest from seq 0 on the adopting relay: ckpt.ingest_seq belongs to the
        # departed home's relay seq namespace and must never skip replicated open-round
        # offers stored under a lower local seq on this relay (intake skips older versions).
        since_seq = 0
    elif genesis_state is not None:
        records = _poll_records_meta(0)
        if records:
            st = replay_streaming_from_state(
                genesis_state,
                records,
                transport,
                fragment_id=p,
                run_epoch=int(syncer.run_epoch),
                start_cursor=0,
                cfg=syncer.cfg,
                bounds=syncer.bounds,
                views=views or syncer.views.get(p),
                sealed_publication=sealed_publication_of(syncer),
            )
        else:
            st = genesis_state
        since_seq = 0
    else:
        raise SyncerError(f"fragment {p}: cannot adopt without relay checkpoint or genesis_state{refused}")
    if records:
        replayed_steps = [
            float(c.step_s)
            for rec in records[-3:]
            for c in getattr(rec, "contributors", ())
            if getattr(c, "disposition", "") == ACCEPTED and float(getattr(c, "step_s", 0.0)) > 0.0
        ]
        if replayed_steps:
            st.meta = dict(st.meta or {})
            st.meta["adopted_step_ema"] = float(statistics.median(replayed_steps))
    if isinstance(head, Mapping) and head.get("known") and int(head.get("version", 0)) > int(st.version):
        raise ReplayError(
            f"fragment {p}: relay head v{head.get('version')} > adopted v{st.version}; "
            f"waiting for departure checkpoint or missing records{refused}"
        )
    # for the update guards of the adopting home (add_fragment): not part of the state, never persisted
    st._replayed_records = [rec for rec in (records or ()) if int(rec.version) <= int(st.version)]
    st._ledger_records = _predecessor_ledger_records(syncer, p, st, poll_recs)
    if syncer._coverage_active() and int(st.version) > 0:
        plan = adopted_coverage_plan(
            int(st.version), str(st.digest), records,
            fetch_record=lambda version: next(
                (rec for rec in _poll_records_meta(int(version) - 1) if int(rec.version) == int(version)), None),
        )
        if plan is not None:
            st.meta = dict(st.meta or {})
            st.meta["coverage_plan"] = [int(plan[0]), int(plan[1]), str(plan[2])]
    return st, since_seq


def _predecessor_ledger_records(syncer: "TrunkSyncer", p: int, st: FragmentSyncState, poll_recs: Any) -> list[tuple[int, Any]]:
    """Sealed recorded guard ledger (`update_guards.recorded_ledger`; an empty list without it): the
    committed records of OTHER fragments that the ledger of fragment `p`'s last home held when it wrote the
    last record of `p`, and that neither this home's ledger nor the adopted checkpoint's holds. The last
    record's frontier (`guard.upto.<fragment>`) names those fragments and how far it had read each; they
    are read from the relays as the replayed records are, each to the relay's head (the home that wrote
    the last record may be this one before a restart: it then holds again everything it had committed).
    With them the successor's ledger is its predecessor's: an identity's ramp position and standing do not
    restart at a takeover, and no frontier this home writes falls behind one already written for `p`.
    A fragment that cannot be read as far as the last record's frontier fails the adoption (`ReplayError`,
    as a missing record of `p` itself does): the home tries again."""
    ug = getattr(syncer, "update_guards", None)
    if ug is None or getattr(ug, "recorded", None) is None or not callable(poll_recs):
        return []
    lock = getattr(ug.recorded, "whole_read_lock", None)
    if lock is None:
        return _ledger_records_from_the_relays(syncer, p, st, poll_recs)
    with lock:              # one whole-run read at a time: the next caller finds it kept and reads nothing twice
        return _ledger_records_from_the_relays(syncer, p, st, poll_recs)


def _ledger_records_from_the_relays(syncer: "TrunkSyncer", p: int, st: FragmentSyncState, poll_recs: Any) -> list[tuple[int, Any]]:
    ug = syncer.update_guards
    replayed = getattr(st, "_replayed_records", None) or ()
    # Once per process, before the ledger of this process is complete: EVERY fragment of the run is read
    # to the relays' head, not only those the last record names. A home that starts again without its
    # state (the same holder: nothing in a record shows the restart) may have committed records of a
    # fragment it no longer serves after the last record of the fragments it serves now; the checker
    # holds every home to its own earlier records (`guard_ledger_frontier_not_allowed`), so the home
    # must hold them again before it stamps a round. Here nothing is best effort: a fragment that cannot
    # be read fails the adoption and the home tries again. The read is made ONCE: it is kept on the
    # ledger until its records are entered, and the fragments adopted meanwhile reuse it (a home that
    # takes eight fragments at a start does not read the run eight times).
    universe = () if getattr(ug.recorded, "own_history_read", False) else tuple(
        int(g) for g in (getattr(syncer, "ledger_run_fragments", None) or ()))
    if not replayed and not universe:
        return []
    from mesh.guards.recorded_ledger import record_stamp

    want = dict(record_stamp(replayed[-1])[1]) if replayed else {}
    have = dict(ug.ledger_frontier())
    ck = ((st.meta or {}).get("update_guards_state") or {}).get("recorded_ledger") if isinstance(st.meta, Mapping) else None
    if isinstance(ck, Mapping):
        for g, u in (ck.get("upto") or {}).items():
            have[int(g)] = max(int(u), int(have.get(int(g), 0)))
    kept = getattr(ug.recorded, "whole_read_cache", None) if universe else None
    whole: set[int] = set()
    prefix: list[tuple[int, Any]] = []
    if kept is not None:
        # the whole-run read another fragment's adoption made a moment ago: its records, and from the
        # relays only what this fragment's last record names beyond them
        prefix = list(kept)
        for g, rec in prefix:
            have[int(g)] = max(int(rec.version), int(have.get(int(g), 0)))
    elif universe:
        whole = {int(g) for g in universe}          # this fragment too: the read serves the others as well
        for g in whole:
            want.setdefault(g, 0)
    if universe:
        st._ledger_whole = True
    out: list[tuple[int, Any]] = []
    for g in sorted(want):
        if int(g) == int(p) and int(g) not in whole:
            continue
        since, upto = int(have.get(int(g), 0)), int(want[g])
        for _page in range(4096):
            try:
                try:
                    items = poll_recs(int(g), since, include_blobs=False)
                except TypeError:
                    items = poll_recs(int(g), since)
            except Exception as exc:  # noqa: BLE001
                if since >= upto and int(g) not in whole:
                    break                      # beyond what the last record read: best effort
                raise ReplayError(
                    f"fragment {p}: the guard ledger of its last home held fragment {int(g)} up to v{upto}; "
                    f"its records from v{since} could not be read ({exc})") from exc
            recs = sorted((rec for rec, _blob in items if int(rec.version) > since), key=lambda r: int(r.version))
            n_before = since
            for rec in recs:
                if int(rec.version) != since + 1:
                    break
                out.append((int(g), rec))
                since = int(rec.version)
            if since == n_before:
                break
        if since < upto:
            raise ReplayError(
                f"fragment {p}: the guard ledger of its last home held fragment {int(g)} up to v{upto}; "
                f"the relays gave its records only up to v{since}")
    if whole:
        ug.recorded.whole_read_cache = list(out)
    return prefix + out


def adopted_coverage_plan(
    version: int, digest: str, records: Sequence[Any], *, fetch_record: Callable[[int], Any],
) -> tuple[int, int, str] | None:
    """``(strata, rotation start, salt)`` of the round open at ``version`` of a fragment being
    adopted, read from the records the previous home committed: the stamp in the record that
    created ``version``, and as salt the digest of the rotation's first version (the genesis
    digest, named by record 1, for the rotation that starts at version 0). ``records`` are the
    ones already read for the replay; ``fetch_record(v)`` reads one more. None when a needed
    record cannot be read: the round then runs unscheduled, as before."""
    from mesh.runtime.trunk_syncer import coverage as COV

    by_version = {int(rec.version): rec for rec in records}

    def _get(v: int) -> Any:
        rec = by_version.get(int(v))
        if rec is None:
            try:
                rec = fetch_record(int(v))
            except Exception:  # noqa: BLE001 - an unreadable record means no plan, never a failed adoption
                rec = None
        return rec

    rec = _get(version)
    if rec is None:
        return None
    strata, start = COV.plan_from_stats(getattr(rec, "stats", None), int(version))
    if start == int(version):
        return strata, start, str(digest)
    if start == 0:
        one = _get(1)
        return None if one is None else (strata, start, str(one.prev_digest))
    first = _get(start)
    return None if first is None else (strata, start, str(first.digest))


def adopt_fragment_from_transport(
    syncer: TrunkSyncer,
    fragment_id: int,
    *,
    views: Mapping[str, Any] | None = None,
    genesis_state: FragmentSyncState | None = None,
    now: float | None = None,
    accept_prior_terms: bool = True,
) -> FragmentSyncState:
    """Adopt ``fragment_id`` onto a running ``TrunkSyncer`` from durable relay state
    using memory-bounded streaming replay (newest checkpoint + committed records +
    paged retained envelopes) without losing an in-flight round when a home dies
    or a new home is added to the fleet."""
    p = int(fragment_id)
    st, since_seq = prepare_adopt_fragment_from_transport(
        syncer, p, views=views, genesis_state=genesis_state,
    )
    syncer.add_fragment(
        p, st, views=views, since_seq=since_seq, now=now, accept_prior_terms=accept_prior_terms,
    )
    return st
