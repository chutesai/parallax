"""Pack-free joiner hydration (HYDRATION_DESIGN.md section 5, implemented).

A node joining a live generation at step S (mesh/runtime/join_admission.py)
builds its state from what the fleet already serves -- never from a tracker,
a join pack or a fleet checkpoint:

  trunk     every fragment's latest COMMITTED publication from its home
            syncer, version-tagged: ``TrunkLearner`` already knows how to do
            this (``request_hydrate`` -> ``run_hydrate`` -> INSTALL_HYDRATE
            swap: Pub := absolute + retained suffix, EF/e := 0, window base
            := that version, pending dropped, optimizer slices reset,
            LR re-warm). ``hydrate_trunk`` drives that machinery to
            completion BEFORE training arms (bounded, with progress lines)
            instead of leaving it to the first steps' polls. A fragment whose
            home reports no publication yet (head unknown) stays at the box's
            deterministic genesis Pub -- genesis-from-seed by construction
            (relays recreate genesis from the seed, never ship bytes).
  experts   the current keyframe HEADS from the relay's head store
            (``ListKeyframeHeads`` / ``FetchKeyframeHead``): each verified
            frame (manifest sha, kind, key, version, checksum, term, run)
            is handed to the consumer's ``stage`` -- the production receiver
            installs it at the next model-safe boundary as a version-jump
            re-root (``allow_version_jump``), seeding its per-key tail /
            active state and restart watermark from the frame itself
            (design section 5.5, option "run the installs through stage()").
            Frames are staged AS THEY ARRIVE (never a whole page first; the
            EVL page-budget lesson) from a bounded worker pool, in a
            background thread that keeps streaming while training runs.
            Keys with no head and no tail are genesis (the deterministic seed
            quantization already in the bank); tail-only keys (chain moved,
            no keyframe yet) and stale heads (head < tail) are reported and
            left to the live lane (EVL sync / owner self-heal), never
            synthesized. Routing to a not-yet-installed expert uses the
            genesis row; its version-anchored evidence is refused by the
            owner until the head lands -- the existing, safe missing-expert
            behaviour (join-pack v1 semantics), verified in tests.
  scalars   router / norms / residual control / QB targets ride the trunk
            lane as ``avg`` members in the production syncer path
            (``_trunk_avg_class_members``); families outside the trunk start
            at genesis and converge through their delta planes exactly as a
            resumed-fresh learner does (MESH_CSRDA_RESUME_FRESH=1).
  optimizer cold (fresh moments) under the joiner's LR ramp
            (MESH_JOIN_LR_RAMP_STEPS, _scheduled_lr_for_completed_step).
  outward   ``ContributionRamp``: the joiner's trunk offers are scaled from
            a floor to 1.0 over a window so a cold node cannot drag the
            aggregate (TrunkLearner ``contribution_scale``: the boundary
            snapshot is pulled toward Pub by the scale; the unsent remainder
            is DROPPED, not banked into EF -- banking would re-credit it at
            full weight later).

Streaming, bounds, progress (D5, b129 2026-09-23): every lane is bounded by
PROGRESS, never by a fixed wall clock sized for a warm box. A lane fails when
it made no progress (an installed fragment / staged key / received byte) for
MESH_JOIN_STALL_S, or when it outlives its size-derived ceiling
``max(floor, safety x bytes_expected / max(measured_rate, min_rate))`` -- the
floor is the legacy MESH_JOIN_TRUNK_TIMEOUT_S / MESH_JOIN_HYDRATION_TIMEOUT_S,
the ceiling scales with the listing and the MEASURED rate. The trunk lane runs
UNPACED before training arms (the MESH_TRUNK_HYDRATE_MBPS budget protects a
training member's bandwidth; a joiner has no training to protect yet). Every
lane prints ``join_hydration=`` JSON lines with per-lane counts, versions,
bytes, rate and ceiling at MESH_JOIN_PROGRESS_S cadence. Training may arm once
the trunk lane is installed (``run_join_hydration`` returns); the expert
thread continues.

Arming is NOT admission (review finding R4, 2026-09-07): a joiner whose
trunk is in but whose experts / planes / indexer are not verified trains
in QUARANTINE -- nothing leaves the box, nothing learned is kept -- until
mesh/runtime/join_gating.py proves per-lane coverage (every routed expert
installed at the relay head or PROVEN never published: ``genesis`` below
is split into ``never_published`` -- absent from a LIVE listing -- and
``unproven`` -- absent from a store with no frame at all, which proves
nothing). See that module for the state machine and the discard rules.

Env (all read here; every default = the joiner-only behaviour, nothing here
runs unless MESH_JOIN_ANY_STEP=1 in the trainer):
  MESH_JOIN_HYDRATION_TIMEOUT_S   expert lane ceiling FLOOR (1800)
  MESH_JOIN_TRUNK_TIMEOUT_S       trunk lane ceiling FLOOR (900)
  MESH_JOIN_STALL_S               no-progress bound per lane (300)
  MESH_JOIN_MIN_RATE_MBPS         rate floor the ceilings assume (2 Mbit/s)
  MESH_JOIN_CEILING_SAFETY        ceiling multiplier over the measured rate (3)
  MESH_JOIN_TRUNK_UNPACED         1 = no hydrate throttle before arming (default 1)
  MESH_JOIN_EXPERT_WORKERS        concurrent head fetches (4)
  MESH_JOIN_EXPERTS_BEFORE_ARM_S  wait this long for the expert lane before
                                  arming (0 = arm as soon as the trunk is in)
  MESH_JOIN_PROGRESS_S            progress line cadence (10)
  MESH_JOIN_RETRY_S               trunk hydrate retry cadence (5)
  MESH_JOIN_STEP_TOLERANCE        legacy cross-host source-step bound (512);
                                  judged on STAMPED heads only (source_step
                                  > 0) -- owner keyframes are unstamped (0)
  MESH_JOIN_VERSION_CLOCK         1 = generation/version identity replaces
                                  owner-local source-step admission checks
  MESH_JOIN_CONTRIBUTION_FLOOR    outward ramp floor (0.1)
  MESH_JOIN_CONTRIBUTION_RAMP_STEPS outward ramp length (default: the LR ramp)
  MESH_JOIN_KEYFRAME_RELAY        relay endpoint for the head store (default:
                                  MESH_EVL_RELAY, the state-plane home)
  MESH_JOIN_REQUIRE_EXPERT_HEADS  1 = refuse to arm when the head store is
                                  unreachable (default 0: arm on the trunk,
                                  experts converge through the live lane)
"""
from __future__ import annotations

from mesh.runtime.join_control_hydration import hydrate_committed  # noqa: F401

from mesh.runtime import threads as _mesh_threads

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
import threading
import time
from typing import Callable, Mapping, Protocol, Sequence


class JoinHydrationError(RuntimeError):
    """Fail closed: the joiner must not arm training on an unfinished lane."""


# TrunkLearner's INSTALL_HYDRATE kind (mirrored here so this module stays
# torch-free at import time for the trainer's pre-torch entry guard; pinned
# equal by tests/runtime/test_join_hydration.py). Only a HYDRATE install
# counts as trunk hydration: an ordinary record install the learner's own
# poll thread may stage carries no EF zeroing / optimizer reset (Review #3).
INSTALL_HYDRATE = "hydrate"


def _env_float(env, name, default):
    raw = str(env.get(name, "") or "").strip()
    return float(raw) if raw else float(default)


def _env_int(env, name, default):
    raw = str(env.get(name, "") or "").strip()
    return int(raw) if raw else int(default)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class JoinHydrationConfig:
    fleet_step: int
    total_timeout_s: float = 1800.0
    trunk_timeout_s: float = 900.0
    expert_workers: int = 4
    experts_before_arm_s: float = 0.0
    progress_every_s: float = 10.0
    retry_s: float = 5.0
    step_tolerance: int = 512
    require_expert_heads: bool = False
    # The head LISTING (metadata only) must complete before the arm checks
    # (unreachable store, fleet-step evidence) run; payload streaming continues
    # in the background afterwards (Review #5). MESH_JOIN_LISTING_TIMEOUT_S.
    listing_timeout_s: float = 120.0
    # D5 progress-based bounds: no progress for ``stall_s`` fails a lane; the ceiling scales with the
    # expected bytes over max(measured rate, ``min_rate_mbps``) x ``ceiling_safety`` (floor = the legacy bound).
    stall_s: float = 300.0
    min_rate_mbps: float = 2.0
    ceiling_safety: float = 3.0
    trunk_unpaced: bool = True
    version_clock: bool = False
    generation: str = ""
    run_id: str = ""

    def __post_init__(self) -> None:
        if self.version_clock and (not self.generation or not self.run_id):
            raise ValueError("version-clock join requires explicit run_id and generation")
        if self.fleet_step < 0:
            raise ValueError("fleet_step must be >= 0")
        if self.total_timeout_s <= 0 or self.trunk_timeout_s <= 0 or self.listing_timeout_s <= 0:
            raise ValueError("hydration timeouts must be positive")
        if not 1 <= self.expert_workers <= 64:
            raise ValueError("expert_workers must be in [1, 64]")
        if self.experts_before_arm_s < 0 or self.progress_every_s <= 0 or self.retry_s < 0:
            raise ValueError("experts_before_arm_s >= 0, progress_every_s > 0, retry_s >= 0")
        if self.step_tolerance < 0:
            raise ValueError("step_tolerance must be >= 0")
        if self.stall_s <= 0 or self.min_rate_mbps <= 0 or self.ceiling_safety < 1:
            raise ValueError("stall_s > 0, min_rate_mbps > 0 and ceiling_safety >= 1 required")
        import math as _math
        bounds = {"total_timeout_s": self.total_timeout_s, "trunk_timeout_s": self.trunk_timeout_s,
                  "listing_timeout_s": self.listing_timeout_s, "stall_s": self.stall_s,
                  "min_rate_mbps": self.min_rate_mbps, "ceiling_safety": self.ceiling_safety}
        infinite = sorted(k for k, v in bounds.items() if not _math.isfinite(float(v)))
        if infinite:
            # an infinite bound would become an infinite in-flight RPC deadline (byte-progress policy)
            raise ValueError(f"hydration bounds must be finite: {infinite}")

    @property
    def min_rate_bytes_per_s(self) -> float:
        return float(self.min_rate_mbps) * 1e6 / 8.0

    def ceiling_s(self, floor_s: float, expected_bytes, measured_bytes_per_s=None) -> float:
        """``max(floor, safety x expected / max(measured, min_rate))``; the floor alone
        when the size is unknown."""
        if not expected_bytes:
            return float(floor_s)
        rate = max(float(measured_bytes_per_s or 0.0), self.min_rate_bytes_per_s)
        return max(float(floor_s), self.ceiling_safety * float(expected_bytes) / rate)

    @classmethod
    def from_env(cls, fleet_step: int, env: Mapping[str, str] | None = None) -> "JoinHydrationConfig":
        env = os.environ if env is None else env
        return cls(
            fleet_step=int(fleet_step),
            total_timeout_s=_env_float(env, "MESH_JOIN_HYDRATION_TIMEOUT_S", 1800.0),
            trunk_timeout_s=_env_float(env, "MESH_JOIN_TRUNK_TIMEOUT_S", 900.0),
            expert_workers=_env_int(env, "MESH_JOIN_EXPERT_WORKERS", 4),
            experts_before_arm_s=_env_float(env, "MESH_JOIN_EXPERTS_BEFORE_ARM_S", 0.0),
            progress_every_s=_env_float(env, "MESH_JOIN_PROGRESS_S", 10.0),
            retry_s=_env_float(env, "MESH_JOIN_RETRY_S", 5.0),
            step_tolerance=_env_int(env, "MESH_JOIN_STEP_TOLERANCE", 512),
            require_expert_heads=str(env.get("MESH_JOIN_REQUIRE_EXPERT_HEADS", "0")).strip() == "1",
            listing_timeout_s=_env_float(env, "MESH_JOIN_LISTING_TIMEOUT_S", 120.0),
            stall_s=_env_float(env, "MESH_JOIN_STALL_S", 300.0),
            min_rate_mbps=_env_float(env, "MESH_JOIN_MIN_RATE_MBPS", 2.0),
            ceiling_safety=_env_float(env, "MESH_JOIN_CEILING_SAFETY", 3.0),
            trunk_unpaced=str(env.get("MESH_JOIN_TRUNK_UNPACED", "1")).strip() != "0",
            version_clock=str(env.get("MESH_JOIN_VERSION_CLOCK", "0")).strip() == "1",
            generation=str(env.get("MESH_FLEET_GENERATION", "") or env.get("MESH_LIVE_GENERATION", "")),
            run_id=str(env.get("MESH_FEDERATED_RELORA_RUN_ID", "") or env.get("MESH_TRUNK_RUN_ID", "")),
        )


# --------------------------------------------------------------------------- the outward ramp


@dataclass(frozen=True)
class ContributionRamp:
    """Scale in [floor, 1] for the joiner's outward contributions, linear from
    ``start_step`` over ``steps`` steps. ``steps <= 0`` = no ramp (1.0)."""

    start_step: int
    floor: float = 0.1
    steps: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError("contribution floor must be in [0, 1]")
        if self.steps < 0:
            raise ValueError("contribution ramp steps must be >= 0")

    def scale(self, step: int) -> float:
        if self.steps <= 0:
            return 1.0
        progress = (int(step) - int(self.start_step)) / float(self.steps)
        progress = min(1.0, max(0.0, progress))
        return float(self.floor + (1.0 - self.floor) * progress)

    @classmethod
    def from_env(cls, start_step: int, env: Mapping[str, str] | None = None) -> "ContributionRamp":
        env = os.environ if env is None else env
        floor = _env_float(env, "MESH_JOIN_CONTRIBUTION_FLOOR", 0.1)
        steps = _env_int(env, "MESH_JOIN_CONTRIBUTION_RAMP_STEPS", _env_int(env, "MESH_JOIN_LR_RAMP_STEPS", 0))
        return cls(start_step=int(start_step), floor=floor, steps=steps)


# --------------------------------------------------------------------------- the trainer's join contract


REQUIRED_JOIN_ENV = (
    ("MESH_PX_NODE_WEIGHT", "0", "learner role"),
    ("MESH_FLEET_CHECKPOINT", "0", "joiners never publish fleet checkpoints"),
    ("MESH_LEARNER_JOIN", "0", "pack-free join never loads a join pack"),
    ("MESH_OWNER_PROMOTE", "0", "a joiner is never an adopter at boot"),
    ("MESH_JOIN_PACK_V2", "0", "no pack"),
    ("MESH_TRUNK_SYNCER", "1", "the trunk lane is the hydration source"),
)


def join_any_step_contract(env: Mapping[str, str], *, start_step: int, init_training_checkpoint,
                           start_line_dir: str) -> list[str]:
    """Missing items of the MESH_JOIN_ANY_STEP=1 contract (empty = OK). Every
    leg is required: a half-configured joiner would train from random weights
    at a positive step or claim the wrong role."""
    missing: list[str] = []
    if not str(start_line_dir or "").strip():
        missing.append("MESH_START_LINE_DIR (the fleet's launch directory)")
    raw = str(env.get("MESH_JOIN_FLEET_STEP", "") or "").strip()
    if not raw.isdigit():
        missing.append("MESH_JOIN_FLEET_STEP (non-negative integer fleet step)")
    elif int(raw) != int(start_step):
        missing.append(f"--start-step == MESH_JOIN_FLEET_STEP ({start_step} != {raw})")
    if init_training_checkpoint:
        missing.append("--init-training-checkpoint must be EMPTY (pack-free join)")
    if _env_int(env, "MESH_JOIN_LR_RAMP_STEPS", 0) <= 0:
        missing.append("MESH_JOIN_LR_RAMP_STEPS > 0")
    for key, value, why in REQUIRED_JOIN_ENV:
        if str(env.get(key, "0" if value == "0" else "")).strip() != value:
            missing.append(f"{key}={value} ({why})")
    return missing


# --------------------------------------------------------------------------- keyframe heads (relay)


@dataclass(frozen=True)
class HeadItem:
    wire_key: str
    base_version: int
    scale_version: int
    writer_term: int
    state_checksum: str
    cid: str
    nbytes: int
    source_step: int
    membership_epoch: int = 0
    tail_epoch: int = 0
    tail_term: int = 0
    tail_version: int = -1
    tail_checksum: str = ""

    @property
    def head_tuple(self) -> tuple[int, int, int]:
        return (int(self.membership_epoch), int(self.writer_term), int(self.base_version))

    @property
    def tail_tuple(self) -> tuple[int, int, int]:
        return (int(self.tail_epoch), int(self.tail_term), int(self.tail_version))

    @property
    def has_frame(self) -> bool:
        return bool(self.cid)

    @property
    def stale(self) -> bool:
        return self.has_frame and self.head_tuple < self.tail_tuple

    @classmethod
    def from_proto(cls, item) -> "HeadItem":
        return cls(
            wire_key=str(item.wire_key), base_version=int(item.base_version),
            scale_version=int(item.scale_version), writer_term=int(item.writer_term),
            state_checksum=str(item.state_checksum), cid=str(item.cid), nbytes=int(item.nbytes),
            source_step=int(item.source_step), membership_epoch=int(item.membership_epoch),
            tail_epoch=int(item.tail_epoch), tail_term=int(item.tail_term),
            tail_version=int(item.tail_version), tail_checksum=str(item.tail_checksum),
        )


class KeyframeHeadSource(Protocol):
    run_id: str

    def list_heads(self, wire_keys: Sequence[str] | None = None) -> list[HeadItem]: ...

    def fetch_head(self, wire_key: str) -> tuple[HeadItem, bytes] | None: ...


class GrpcKeyframeHeadSource:
    """The production source: one relay's head store over its gRPC stub
    (the state-plane home relay; per-relay by design, design section 3)."""

    def __init__(self, stub, *, run_id: str, timeout_s: float = 120.0, min_rate_bytes_per_s: float = 2e6 / 8.0,
                 safety: float = 3.0) -> None:
        self.stub = stub
        self.run_id = str(run_id)
        self.timeout_s = float(timeout_s)
        self.min_rate_bytes_per_s = float(min_rate_bytes_per_s)
        self.safety = float(safety)

    def fetch_timeout_s(self, nbytes: int | None) -> float:
        """Per-key bound (D5): the fixed 120 s floor, raised for a big frame to the
        time it takes at the minimum rate x safety (a cold WAN box fetching a large
        keyframe is slow, not broken)."""
        if not nbytes or self.min_rate_bytes_per_s <= 0:
            return self.timeout_s
        return max(self.timeout_s, self.safety * float(nbytes) / self.min_rate_bytes_per_s)

    @classmethod
    def from_endpoint(cls, endpoint: str, *, run_id: str, timeout_s: float = 120.0,
                      min_rate_bytes_per_s: float = 2e6 / 8.0, safety: float = 3.0) -> "GrpcKeyframeHeadSource":
        import grpc

        from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
        from mesh.runtime.backbone.tls import make_grpc_channel

        channel = make_grpc_channel(
            endpoint,
            options=[("grpc.max_send_message_length", 256 * 1024 * 1024),
                     ("grpc.max_receive_message_length", 256 * 1024 * 1024)],
        )
        source = cls(pb_grpc.BackboneStub(channel), run_id=run_id, timeout_s=timeout_s,
                     min_rate_bytes_per_s=min_rate_bytes_per_s, safety=safety)
        source._channel = channel  # type: ignore[attr-defined]
        return source

    def verify_generation(self, generation: str) -> None:
        from mesh.runtime.backbone import backbone_pb2 as pb
        response = self.stub.Ping(pb.PingRequest(), timeout=self.timeout_s)
        if not generation or str(response.live_generation) != str(generation):
            raise JoinHydrationError("keyframe relay generation mismatch")

    def list_heads(self, wire_keys: Sequence[str] | None = None) -> list[HeadItem]:
        from mesh.runtime.backbone import backbone_pb2 as pb

        listing = self.stub.ListKeyframeHeads(
            pb.KeyframeHeadQuery(run_id=self.run_id, wire_keys=list(wire_keys or ())), timeout=self.timeout_s,
        )
        return [HeadItem.from_proto(item) for item in listing.items]

    def fetch_head(self, wire_key: str) -> tuple[HeadItem, bytes] | None:
        return self.fetch_head_sized(wire_key, None)

    def fetch_head_sized(self, wire_key: str, nbytes: int | None) -> tuple[HeadItem, bytes] | None:
        from mesh.runtime.backbone import backbone_pb2 as pb

        deadline = time.monotonic() + self.fetch_timeout_s(nbytes)
        for attempt in range(12):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise JoinHydrationError("keyframe materialization deadline")
            frame = self.stub.FetchKeyframeHead(
                pb.KeyframeHeadFetch(run_id=self.run_id, wire_key=str(wire_key)), timeout=remaining,
            )
            if frame.found or frame.error != "materialization_busy_retry":
                break
            time.sleep(min(0.05 * (attempt + 1), max(0., deadline-time.monotonic())))
        if not frame.found:
            return None
        return HeadItem.from_proto(frame.item), bytes(frame.payload)

    def close(self) -> None:
        channel = getattr(self, "_channel", None)
        if channel is not None:
            channel.close()


def verify_keyframe_frame(payload: bytes, head: HeadItem, *, run_id: str):
    """Parse + bind one fetched frame to the head that named it. Returns the
    ``ExpertStateArtifact`` (payload sha256 verified by the parser). The full
    tensor decode against (version, scale, checksum) happens in the
    receiver's prepare -- the production gate every live keyframe passes."""
    from mesh.runtime.async_expert_state import ExpertStateArtifact

    artifact = ExpertStateArtifact.from_bytes(payload)
    manifest = artifact.manifest
    problems = []
    if manifest.kind != "keyframe":
        problems.append(f"kind={manifest.kind}")
    if manifest.key.wire_key != head.wire_key:
        problems.append(f"key={manifest.key.wire_key}")
    if int(manifest.new_version) != int(head.base_version):
        problems.append(f"version={manifest.new_version}!={head.base_version}")
    if str(manifest.new_checksum) != str(head.state_checksum):
        problems.append("checksum")
    if int(manifest.writer_term) != int(head.writer_term):
        problems.append(f"term={manifest.writer_term}!={head.writer_term}")
    if int(manifest.membership_epoch) != int(head.membership_epoch):
        problems.append("membership_epoch")
    if str(manifest.run_id) != str(run_id):
        problems.append(f"run={manifest.run_id}")
    if problems:
        raise JoinHydrationError(f"keyframe head {head.wire_key} frame does not match its head: " + ",".join(problems))
    return artifact


# --------------------------------------------------------------------------- reports


@dataclass
class TrunkHydrationReport:
    versions: dict[int, int] = field(default_factory=dict)
    digests: dict[int, str] = field(default_factory=dict)
    hydrated: list[int] = field(default_factory=list)
    genesis: list[int] = field(default_factory=list)
    seconds: float = 0.0
    bytes_received: int = 0
    attempts: int = 0
    non_hydrate_installs_seen: int = 0
    expected_bytes: int = 0
    ceiling_s: float = 0.0
    skipped: list[int] = field(default_factory=list)     # fragments outside a subset re-hydrate
    local_bases: int = 0                                  # delta re-hydrate: absolutes served from the box's own Pub
    relay_absolutes: int = 0                              # ... and those that still came from the relay

    def summary(self) -> dict:
        versions = list(self.versions.values())
        return {
            "fragments": len(self.versions), "hydrated": len(self.hydrated), "genesis": len(self.genesis),
            "version_min": min(versions) if versions else 0, "version_max": max(versions) if versions else 0,
            "seconds": round(self.seconds, 1), "bytes": int(self.bytes_received), "attempts": self.attempts,
            "non_hydrate_installs_replaced": int(self.non_hydrate_installs_seen),
            "expected_bytes": int(self.expected_bytes), "ceiling_s": round(float(self.ceiling_s), 1),
            **({"skipped": len(self.skipped)} if self.skipped else {}),
        }


@dataclass
class ExpertHydrationReport:
    expected: int = 0
    heads: int = 0
    # ``genesis`` = keys absent from the listing. ``store_live`` says whether
    # that absence PROVES anything (at least one frame exists for this run):
    # the gate counts an absent key as never published only when it does.
    genesis: list[str] = field(default_factory=list)
    store_live: bool = False
    tail_only: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    staged: dict[str, int] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    remaining: int = 0
    bytes_received: int = 0
    seconds: float = 0.0
    source_step_max: int = -1
    source_step_min: int = -1
    listing_error: str = ""
    complete: bool = False
    timed_out: bool = False
    expected_bytes: int = 0
    ceiling_s: float = 0.0
    stalled: bool = False

    def summary(self) -> dict:
        versions = list(self.staged.values())
        return {
            "expected": self.expected, "heads": self.heads, "staged": len(self.staged),
            "genesis": len(self.genesis), "tail_only": len(self.tail_only), "stale": len(self.stale),
            "refused": len(self.refused), "failed": len(self.failed), "remaining": int(self.remaining),
            "version_min": min(versions) if versions else 0, "version_max": max(versions) if versions else 0,
            "source_step_min": self.source_step_min, "source_step_max": self.source_step_max,
            "bytes": int(self.bytes_received), "seconds": round(self.seconds, 1),
            "complete": bool(self.complete), "timed_out": bool(self.timed_out), "store_live": bool(self.store_live),
            "expected_bytes": int(self.expected_bytes), "ceiling_s": round(float(self.ceiling_s), 1),
            **({"stalled": True} if self.stalled else {}),
            **({"listing_error": self.listing_error} if self.listing_error else {}),
        }


def _emit(log, lane: str, payload: Mapping) -> None:
    try:
        log("join_hydration=" + json.dumps({"lane": lane, **payload}, sort_keys=True), flush=True)
    except TypeError:
        log("join_hydration=" + json.dumps({"lane": lane, **payload}, sort_keys=True))
    except OSError:
        pass


# --------------------------------------------------------------------------- trunk lane


def _fragment_bytes(learner, ids) -> int:
    """Expected absolute bytes for ``ids`` (bf16 numel x 2 from the learner's
    layouts); 0 when the learner exposes no layouts (the ceiling then falls
    back to its floor and the stall timer alone governs)."""
    layout_of = getattr(learner, "layout", None)
    if not callable(layout_of):
        return 0
    total = 0
    for p in ids:
        try:
            total += int(getattr(layout_of(int(p)), "numel", 0) or 0) * 2
        except Exception:  # noqa: BLE001 - a sizing failure only loses the ceiling's scale
            return 0
    return total


class LocalBaseTransport:
    """Delta re-hydrate (D5, quarantine exit): serve each fragment's ABSOLUTE
    from the box's own installed publication (``learner.pub(p)`` at
    ``learner.version(p)`` -- the exact bytes a hydrate or record install
    produced, wire dtype) so the INSTALL_HYDRATE replays only the committed
    records since then. The install is still a full HYDRATE (theta := Pub,
    EF := 0, optimizer slices reset): everything learned in quarantine is
    discarded exactly as before, but the bytes on the wire are the records
    that moved, not the whole trunk twice. The learner re-verifies every digest;
    a local base that fails (retention gap, digest) is served once only -- the
    retry goes to the relay's absolute (``inner``). Everything else delegates."""

    def __init__(self, inner, learner, *, max_records: int = 16) -> None:
        self._inner = inner
        self._learner = learner
        self._served: set[int] = set()
        self.local_bases = 0
        self.relay_absolutes = 0
        # beyond this many moved versions a fresh absolute is cheaper than the record replay
        self.max_records = int(max_records)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def fetch_absolute(self, fragment_id, version):
        p = int(fragment_id)
        if p not in self._served:
            self._served.add(p)
            try:
                installed = int(self._learner.version(p))
                if 0 < installed <= int(version) and int(version) - installed <= self.max_records:
                    import torch

                    from mesh.runtime.trunk_syncer import router_avg

                    flat = self._learner.pub(p).detach().reshape(-1)
                    dtype = router_avg.wire_dtype_of(self._learner.layout(p))
                    flat = flat.to(dtype=dtype).cpu().contiguous()
                    raw = flat.view(torch.int16) if dtype is torch.bfloat16 else flat
                    self.local_bases += 1
                    return installed, raw.numpy().tobytes()
            except Exception:  # noqa: BLE001 - no local base: the relay's absolute below
                pass
        self.relay_absolutes += 1
        return self._inner.fetch_absolute(fragment_id, version)


class _Pacing:
    """Lift the learner's MESH_TRUNK_HYDRATE_MBPS throttle for the block (a
    joiner before arming has no training bandwidth to protect); restored on
    exit. No-op for a learner without the hook."""

    def __init__(self, learner, unpaced: bool) -> None:
        self.learner = learner
        self.unpaced = bool(unpaced)
        self.previous = None

    def __enter__(self):
        hook = getattr(self.learner, "set_hydrate_unpaced", None)
        if self.unpaced and callable(hook):
            self.previous = hook(True)
        return self

    def __exit__(self, *exc):
        hook = getattr(self.learner, "set_hydrate_unpaced", None)
        if self.previous is not None and callable(hook):
            hook(bool(self.previous))
        return False


def hydrate_trunk(learner, *, cfg: JoinHydrationConfig, clock: Callable[[], float] = time.monotonic,
                  sleep: Callable[[float], None] = time.sleep, log=print, swap: bool = True,
                  fragments: Sequence[int] | None = None, unpaced: bool | None = None,
                  local_base: bool = False) -> TrunkHydrationReport:
    """Drive the learner's hydrate to completion for EVERY fragment (or the
    ``fragments`` subset: a delta re-hydrate) and swap the installs (trainer
    thread, before any optimizer step). ``swap=False`` leaves the installs
    STAGED for the trainer's model-safe boundary (which swaps AND fans them
    out to the box's other ranks).

    Bounded by progress (D5): JoinHydrationError when no fragment installed and
    no byte arrived for ``cfg.stall_s``, or when the lane outlives
    ``cfg.ceiling_s(trunk_timeout_s, expected bytes, measured rate)``.
    ``unpaced`` (default ``cfg.trunk_unpaced``): lift the hydrate throttle.
    ``local_base``: serve absolutes from the installed publications
    (``LocalBaseTransport``) so only the moved records are downloaded."""
    if local_base and getattr(learner, "transport", None) is not None:
        inner = learner.transport
        learner.transport = LocalBaseTransport(inner, learner)
        local_base_transport = learner.transport
        try:
            report = hydrate_trunk(learner, cfg=cfg, clock=clock, sleep=sleep, log=log, swap=swap,
                                   fragments=fragments, unpaced=unpaced, local_base=False)
            report.local_bases = int(local_base_transport.local_bases)
            report.relay_absolutes = int(local_base_transport.relay_absolutes)
            return report
        finally:
            learner.transport = inner
    started = clock()
    all_ids = [int(p) for p in learner.fragment_ids]
    ids = all_ids if fragments is None else [int(p) for p in fragments if int(p) in set(all_ids)]
    report = TrunkHydrationReport()
    report.skipped = sorted(set(all_ids) - set(ids))
    report.expected_bytes = _fragment_bytes(learner, ids)
    remaining = set(ids)
    ceiling = cfg.ceiling_s(cfg.trunk_timeout_s, report.expected_bytes)
    # Review r4: one fragment's download is a single synchronous RPC -- invisible to this watchdog until
    # it lands. Its time at the minimum (then the measured) rate x safety is the least stall bound and
    # the transport's RPC deadline for the call (restored after), so a slow link is never cut off by a
    # fixed 120 s deadline while the stall timer still catches a genuinely dead pull.
    max_fragment = max((_fragment_bytes(learner, [p]) for p in ids), default=0)

    def fragment_s(rate=None) -> float:
        return cfg.ceiling_safety * float(max_fragment) / max(float(rate or 0.0), cfg.min_rate_bytes_per_s)
    transport = getattr(learner, "transport", None)
    # In-RPC byte progress (trunk_transport.blob_policy): a learner + transport that support it run
    # the HYDRATE workers' blob reads with no size-derived deadline and a watchdog that cancels a
    # stream delivering no frame for the stall bound -- one large fragment on a slow-but-steady link
    # is never cut off, a dead link still fails. The policy is per worker thread (the learner's poll
    # thread keeps its fixed deadline) and its byte counter is this lane's own, so it resets the
    # lane's stall timer while a fragment is still in flight. The RPC deadline is the lane's CURRENT
    # ceiling (a stream that never ends cannot outlive the lane). Progress is seen per relay frame
    # (MAX_FRAME_BYTES), so the stall bound covers two frames at MESH_JOIN_MIN_RATE_MBPS.
    install = getattr(learner, "set_hydrate_rpc_policy", None)
    if callable(install) and callable(getattr(transport, "blob_policy", None)):
        from mesh.runtime.backbone.trunk_transport import ByteProgress, min_stall_for_rate
        progress = ByteProgress()
        byte_stall = max(float(cfg.stall_s), min_stall_for_rate(cfg.min_rate_bytes_per_s))
        deadline = [time.monotonic() + float(ceiling)]
        previous = install({"stall_s": byte_stall, "progress": progress,
                            "max_s": lambda: max(1.0, deadline[0] - time.monotonic())})
        try:
            return _hydrate_loop(learner, cfg, clock, sleep, log, swap, ids, all_ids, report, remaining, started,
                                 ceiling, fragment_s, unpaced, stream_progress=progress.snapshot,
                                 byte_stall_s=byte_stall, deadline=deadline)
        finally:
            install(previous)
    original_timeout = getattr(transport, "timeout_s", None)
    if isinstance(original_timeout, (int, float)) and max_fragment:
        transport.timeout_s = max(float(original_timeout), fragment_s() + 60.0)
    try:
        return _hydrate_loop(learner, cfg, clock, sleep, log, swap, ids, all_ids, report, remaining, started,
                             ceiling, fragment_s, unpaced)
    finally:
        if isinstance(original_timeout, (int, float)) and max_fragment:
            transport.timeout_s = original_timeout


def _hydrate_loop(learner, cfg, clock, sleep, log, swap, ids, all_ids, report, remaining, started, ceiling,
                  fragment_s, unpaced, stream_progress=None, byte_stall_s=None, deadline=None):
    genesis: set[int] = set()
    ready_by_id: dict[int, object] = {}

    def received_bytes() -> float:
        # in-RPC stream bytes when the transport counts them (a fragment still in flight IS progress),
        # else the learner's completed-download counter
        if stream_progress is not None:
            return float(stream_progress().get("bytes", 0) or 0)
        return float(learner.metrics().get("bytes_received", 0.0) or 0.0)
    bytes_before = received_bytes()
    learner_bytes_before = float(learner.metrics().get("bytes_received", 0.0) or 0.0)
    next_progress = started
    last_progress_at = started
    last_bytes = bytes_before
    last_done = 0
    with _Pacing(learner, cfg.trunk_unpaced if unpaced is None else unpaced):
        while remaining:
            report.attempts += 1
            fragments_m = learner.metrics().get("fragments", {})
            staged = {int(i.fragment_id): i for i in (learner.poll_installs() or ())}
            # (Re)run every remaining fragment that is not mid-download (the
            # learner's own side thread may be serving the flag) and does not
            # already hold a staged HYDRATE. A staged ordinary record install
            # (the poll thread caught up inside retention) is NOT hydration: the
            # re-run replaces it (``_run_hydrate`` clears ``slot.ready``).
            to_run = [p for p in sorted(remaining)
                      if not fragments_m.get(p, fragments_m.get(str(p), {})).get("hydrating")
                      and not (p in staged and str(staged[p].kind) == INSTALL_HYDRATE)]
            report.non_hydrate_installs_seen += sum(1 for p in to_run if p in staged)
            if to_run:
                learner.request_hydrate(to_run, reason="join")
                learner.run_hydrate(to_run)
            for item in learner.poll_installs() or ():
                if str(item.kind) == INSTALL_HYDRATE:
                    ready_by_id[int(item.fragment_id)] = item
                # any other kind staged meanwhile is replaced on the next pass
            fragments_m = learner.metrics().get("fragments", {})
            for p in sorted(remaining):
                row = fragments_m.get(p, fragments_m.get(str(p), {}))
                if p in ready_by_id:
                    remaining.discard(p)
                elif row.get("needs_hydrate") or row.get("hydrating") or row.get("ready"):
                    continue  # failed download (retried after the back-off) or a non-hydrate install to replace
                else:
                    genesis.add(p)  # head unknown: nothing published yet, genesis Pub stands
                    remaining.discard(p)
            now = clock()
            received = received_bytes()
            done = len(ready_by_id) + len(genesis)
            if done > last_done or received > last_bytes:
                last_progress_at = now          # the stall timer resets on every installed fragment or byte
                last_done, last_bytes = done, received
            elapsed = max(now - started, 1e-9)
            rate = (received - bytes_before) / elapsed if received > bytes_before else None
            ceiling = cfg.ceiling_s(cfg.trunk_timeout_s, report.expected_bytes, rate)
            if done > 0 and remaining:
                # steady fragment-level progress projects its own ceiling (never below the byte ceiling)
                ceiling = max(ceiling, cfg.ceiling_safety * elapsed * float(len(ids)) / float(done))
            if now >= next_progress or not remaining:
                _emit(log, "trunk", {"fleet_step": cfg.fleet_step, "ready": len(ready_by_id), "genesis": len(genesis),
                                     "remaining": sorted(remaining), "attempt": report.attempts,
                                     "elapsed_s": round(now - started, 1), "bytes": int(received - bytes_before),
                                     "expected_bytes": int(report.expected_bytes),
                                     "rate_mbps": round((rate or 0.0) * 8 / 1e6, 2), "ceiling_s": round(ceiling, 1),
                                     "stall_s": round(now - last_progress_at, 1)})
                next_progress = now + cfg.progress_every_s
            # with the in-RPC byte watch the stall bound is the byte bound itself (a stream that stalls is
            # cancelled by the transport); without it one fragment's download is invisible until it lands
            stall_s = float(byte_stall_s) if stream_progress is not None else max(cfg.stall_s, fragment_s(rate))
            if deadline is not None:
                # the in-flight RPCs' deadline follows the lane's current ceiling (real monotonic time)
                deadline[0] = time.monotonic() + max(0.0, ceiling - (now - started))
            if remaining:
                if now - last_progress_at >= stall_s:
                    raise JoinHydrationError(
                        f"trunk hydration did not finish: no progress for {now - last_progress_at:.0f}s "
                        f"(stall bound {stall_s:.0f}s = max(MESH_JOIN_STALL_S, one fragment at the measured rate or "
                        f"MESH_JOIN_MIN_RATE_MBPS={cfg.min_rate_mbps:g} x {cfg.ceiling_safety:g})); "
                        f"fragments {sorted(remaining)} pending")
                if now - started >= ceiling:
                    raise JoinHydrationError(
                        f"trunk hydration did not finish within its ceiling {ceiling:.0f}s "
                        f"({int(report.expected_bytes)} bytes expected); fragments {sorted(remaining)} pending")
                wait = min(stall_s - (now - last_progress_at), ceiling - (now - started))
                sleep(min(cfg.retry_s, max(0.0, wait)) if cfg.retry_s > 0 else 0.0)
    if ready_by_id and swap:
        learner.swap_installs([ready_by_id[p] for p in sorted(ready_by_id)])
    for p in all_ids:
        staged_item = ready_by_id.get(p)
        if staged_item is not None and not swap:
            report.versions[p] = int(staged_item.version)
            report.digests[p] = str(staged_item.digest)
        else:
            report.versions[p] = int(learner.version(p))
            report.digests[p] = str(learner.digest(p))
    report.hydrated = sorted(ready_by_id)
    report.genesis = sorted(genesis)
    report.bytes_received = int(float(learner.metrics().get("bytes_received", 0.0) or 0.0) - learner_bytes_before)
    report.seconds = clock() - started
    report.ceiling_s = float(ceiling)
    _emit(log, "trunk", {"fleet_step": cfg.fleet_step, "installed": True, **report.summary(),
                         "versions": {str(p): v for p, v in sorted(report.versions.items())}})
    return report


# --------------------------------------------------------------------------- expert lane


class ExpertHydration:
    """Stream the relay's keyframe heads into ``stage`` (thread-safe: the
    receiver's stage takes its own lock). ``start()`` runs it on a daemon
    thread; ``run()`` inline. Every fetched frame is verified against its
    head before staging. Bounded by progress (D5): the stream stops when no
    key completed and no byte arrived for ``cfg.stall_s``, or when it outlives
    ``cfg.ceiling_s(total_timeout_s, listed bytes, measured rate)``; unfetched
    keys are then reported ``deadline``."""

    def __init__(self, source, wire_keys: Sequence[str], *, stage: Callable[[object], bool],
                 cfg: JoinHydrationConfig, clock: Callable[[], float] = time.monotonic, log=print) -> None:
        self.source = source
        self.wire_keys = [str(k) for k in wire_keys]
        self.stage = stage
        self.cfg = cfg
        self.clock = clock
        self.log = log
        self.report = ExpertHydrationReport(expected=len(self.wire_keys))
        self.done = threading.Event()
        self.listed = threading.Event()   # the head listing finished (success or error): arm checks may run
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self.stage_order: list[str] = []  # keys in the order they were staged (tests)
        self._started = 0.0
        self._last_progress_at = 0.0
        self._expired_latched = False
        self._inflight = 0
        self._completed = 0
        self._total_keys = 0

    # -- lifecycle --------------------------------------------------------
    def start(self) -> "ExpertHydration":
        self._thread = _mesh_threads.Thread(target=self._guarded, name="join-expert-hydration", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def wait(self, timeout_s: float | None = None) -> bool:
        return self.done.wait(timeout_s)

    @property
    def error(self) -> BaseException | None:
        return self._error

    def _guarded(self) -> None:
        try:
            self.run()
        except BaseException as exc:  # noqa: BLE001 - surfaced through .error, never kills the trainer
            self._error = exc
            with self._lock:
                self.report.listing_error = self.report.listing_error or f"{type(exc).__name__}: {exc}"
            self.listed.set()
            self.done.set()

    # -- the pull ---------------------------------------------------------
    def _expired(self) -> bool:
        """Stall or ceiling (D5); latched once true."""
        if self._expired_latched:
            return True
        now = self.clock()
        with self._lock:
            elapsed = max(now - self._started, 1e-9)
            got = self.report.bytes_received
            rate = got / elapsed if got > 0 else None
            self.report.ceiling_s = self.cfg.ceiling_s(self.cfg.total_timeout_s, self.report.expected_bytes, rate)
            # Review r4 P2: many small keys are latency-bound, not byte-bound -- project the observed
            # per-key completion rate over the whole listing (x safety) as well
            done = self._completed
            if done > 0 and self._total_keys > done:
                projected = self.cfg.ceiling_safety * elapsed * float(self._total_keys) / float(done)
                self.report.ceiling_s = max(self.report.ceiling_s, projected)
            # Review r3: a fetch in flight is bounded by its own size-derived RPC deadline; the lane only
            # stalls when nothing is in flight and nothing completed for stall_s
            stalled = self._inflight == 0 and now - self._last_progress_at >= self.cfg.stall_s
            over = now - self._started >= self.report.ceiling_s
            if stalled:
                self.report.stalled = True
        if stalled or over:
            self._expired_latched = True
        return self._expired_latched

    def _progressed(self, completed: bool = False) -> None:
        self._last_progress_at = self.clock()
        if completed:
            self._completed += 1

    def _fetch(self, head: HeadItem):
        sized = getattr(self.source, "fetch_head_sized", None)
        if callable(sized):
            return sized(head.wire_key, int(head.nbytes or 0) or None)
        return self.source.fetch_head(head.wire_key)

    def run(self) -> ExpertHydrationReport:
        started = self.clock()
        self._started = started
        self._last_progress_at = started
        self._expired_latched = False
        report = self.report
        try:
            heads = {h.wire_key: h for h in self.source.list_heads(self.wire_keys)}
        except Exception as exc:  # noqa: BLE001 - the relay may predate the head store
            with self._lock:
                report.listing_error = f"{type(exc).__name__}: {exc}"
                report.seconds = self.clock() - started
            _emit(self.log, "experts", {"error": report.listing_error, **report.summary()})
            self.listed.set()
            self.done.set()
            return report
        to_fetch: list[HeadItem] = []
        with self._lock:
            report.heads = sum(1 for h in heads.values() if h.has_frame)
            report.store_live = report.heads > 0
            for key in self.wire_keys:
                head = heads.get(key)
                if head is None:
                    report.genesis.append(key)
                elif not head.has_frame:
                    report.tail_only.append(key)
                    to_fetch.append(head)
                else:
                    if head.stale:
                        report.stale.append(key)
                    to_fetch.append(head)
            # Step evidence comes from STAMPED heads only. Owner-minted keyframes
            # (genesis census, repair, lineage reset: federated_relora_async
            # encode_keyframe) carry source_step 0 = "no step stamp", and the
            # relay's head row advances on owner keyframes or on fetch-time
            # materialization only, so a live store can list every head at 0
            # while its tails move (2026-09-12 CPU soak: fleet_step 3434, 12
            # heads at source_step 0, 7 stale -- refused as "stale or foreign").
            # 0 is not positive evidence of anything; the legacy bound below
            # (check_fleet_step_evidence) must never read it as "step 0".
            steps = [int(h.source_step) for h in to_fetch if int(h.source_step) > 0]
            report.source_step_max = max(steps) if steps else -1
            report.source_step_min = min(steps) if steps else -1
            report.remaining = len(to_fetch)
            report.expected_bytes = sum(int(h.nbytes or 0) for h in to_fetch)
            self._total_keys = len(to_fetch)
            report.ceiling_s = self.cfg.ceiling_s(self.cfg.total_timeout_s, report.expected_bytes)
        _emit(self.log, "experts", {"phase": "listed", **report.summary()})
        self.listed.set()
        next_progress = started + self.cfg.progress_every_s

        def one(head: HeadItem) -> None:
            if self._stop.is_set() or self._expired():
                return
            with self._lock:
                self._inflight += 1
            try:
                found = self._fetch(head)
            except Exception as exc:  # noqa: BLE001 - per-key failure, counted, never fatal
                with self._lock:
                    self._inflight -= 1
                    report.failed[head.wire_key] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    report.remaining -= 1
                self._progressed(completed=True)   # a finished (failed) RPC restarts the stall clock
                return
            with self._lock:
                self._inflight -= 1
            self._progressed(completed=True)  # the RPC completed: the stall clock restarts from here
            try:
                if found is None:
                    if not head.has_frame:
                        # Listed tail-only (the owner's keyframe is still delayed): nothing to
                        # fetch yet is the EXPECTED outcome, not a fetch failure. The key stays
                        # in ``tail_only``; the join gate's refetch streams it once a frame lands.
                        # (c2c48d3 surfaced ``failed`` into the coverage lane, which turned this
                        # into a permanent ``fetch_failed`` that blocked admission.)
                        with self._lock:
                            report.remaining -= 1
                        self._progressed()
                        return
                    raise JoinHydrationError("head vanished between list and fetch")
                served, payload = found
                artifact = verify_keyframe_frame(payload, served, run_id=self.source.run_id)
                if served.head_tuple < head.head_tuple:
                    raise JoinHydrationError("head rolled back since listing")
                accepted = bool(self.stage(artifact))
            except Exception as exc:  # noqa: BLE001 - per-key failure, counted, never fatal
                with self._lock:
                    report.failed[head.wire_key] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    report.remaining -= 1
                return
            self._progressed()
            with self._lock:
                report.bytes_received += len(payload)
                report.remaining -= 1
                # A fetch may serve a FRESHER head than the listing (the relay
                # materializes a stale head from its EVL bank, stamped with the
                # bank slot's source step): a VERIFIED served stamp is step
                # evidence whether or not this receiver staged the frame (a
                # receiver already holding the artifact refuses the duplicate
                # -- Review r1 #4), so the receipt and an arm check that waited
                # for the stream judge what the relay actually served.
                if int(served.source_step) > 0:
                    report.source_step_max = max(int(report.source_step_max), int(served.source_step))
                    report.source_step_min = (int(served.source_step) if report.source_step_min < 0
                                              else min(int(report.source_step_min), int(served.source_step)))
                if accepted:
                    if not served.stale and served.head_tuple >= head.tail_tuple:
                        if head.wire_key in report.tail_only:
                            report.tail_only.remove(head.wire_key)
                        if head.wire_key in report.stale:
                            report.stale.remove(head.wire_key)
                    report.staged[head.wire_key] = int(served.base_version)
                    self.stage_order.append(head.wire_key)
                else:
                    report.refused[head.wire_key] = "stage_refused"

        with _mesh_threads.ThreadPoolExecutor(max_workers=self.cfg.expert_workers, thread_name_prefix="join-expert-fetch") as pool:
            futures = [pool.submit(one, head) for head in to_fetch]
            for future in futures:
                while not future.done():
                    future_done = future.done()
                    if future_done:
                        break
                    now = self.clock()
                    if now >= next_progress:
                        with self._lock:
                            report.seconds = now - started
                            payload = report.summary()
                        _emit(self.log, "experts", {"phase": "streaming", **payload})
                        next_progress = now + self.cfg.progress_every_s
                    self._expired()           # latch stall / ceiling so queued workers stop at once
                    time.sleep(0.05)
                future.result()
        with self._lock:
            report.seconds = self.clock() - started
            report.timed_out = report.remaining > 0 and self._expired_latched
            unfetched = [h.wire_key for h in to_fetch if h.wire_key not in report.staged
                         and h.wire_key not in report.failed and h.wire_key not in report.refused]
            for key in unfetched:
                report.failed[key] = "deadline"
            report.remaining = 0
            report.complete = not report.failed and not report.refused and not report.tail_only and not report.stale
            payload = report.summary()
        _emit(self.log, "experts", {"phase": "done", **payload})
        self.done.set()
        return report


# --------------------------------------------------------------------------- orchestration


@dataclass
class JoinHydrationResult:
    trunk: TrunkHydrationReport
    experts: ExpertHydration | None
    fleet_step: int

    def receipt_summary(self) -> dict:
        out = {"fleet_step": int(self.fleet_step), "trunk": self.trunk.summary()}
        if self.experts is not None:
            with self.experts._lock:
                out["experts"] = self.experts.report.summary()
        return out


def check_fleet_step_evidence(fleet_step: int, report: ExpertHydrationReport, *, tolerance: int) -> None:
    """The claimed fleet step must be consistent with the newest STAMPED
    keyframe head's step: a claim far below the state's step would run the
    schedule against the wrong clock; far above it is a stale/foreign store.
    Fails closed on positive evidence only: no heads, or heads that carry no
    step stamp (source_step 0 -- every owner-minted keyframe), is no
    evidence (``report.source_step_max`` is -1 then, see the listing).
    Legacy bound: a version-clock join (MESH_JOIN_VERSION_CLOCK=1, the
    production join form) never runs it."""
    if report.source_step_max < 0:
        return
    if int(fleet_step) < report.source_step_max - int(tolerance):
        raise JoinHydrationError(
            f"fleet_step {fleet_step} is more than {tolerance} steps below the newest keyframe head "
            f"(source_step {report.source_step_max}); regenerate the join wrapper at the current fleet step"
        )
    if int(fleet_step) > report.source_step_max + 4 * int(tolerance) and report.heads:
        raise JoinHydrationError(
            f"fleet_step {fleet_step} is far beyond every keyframe head (max source_step {report.source_step_max}); "
            "the relay's head store looks stale or foreign -- refusing to arm on it"
        )


def run_join_hydration(*, learner, source, wire_keys: Sequence[str], stage, cfg: JoinHydrationConfig,
                       clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                       log=print, swap: bool = True) -> JoinHydrationResult:
    """The joiner protocol: trunk to completion (blocking), then the expert
    stream in the background; returns once training may arm. ``source`` None
    = no head store reachable (refused when MESH_JOIN_REQUIRE_EXPERT_HEADS=1,
    else the live lane converges the bank). ``swap``: see ``hydrate_trunk``."""
    if cfg.version_clock:
        if source is None or str(getattr(source, "run_id", "")) != cfg.run_id:
            raise JoinHydrationError("version-clock join requires a matching expert run")
        verify = getattr(source, "verify_generation", None)
        if not callable(verify):
            raise JoinHydrationError("expert source cannot verify live generation")
        verify(cfg.generation)
    _emit(log, "start", {"fleet_step": cfg.fleet_step, "fragments": len(list(learner.fragment_ids)),
                         "expert_keys": len(list(wire_keys)), "expert_source": source is not None})
    trunk = hydrate_trunk(learner, cfg=cfg, clock=clock, sleep=sleep, log=log, swap=swap)
    experts = None
    if source is not None:
        experts = ExpertHydration(source, wire_keys, stage=stage, cfg=cfg, clock=clock, log=log).start()
        # The LISTING must land before the arm checks (never race the thread);
        # payload streaming continues in the background afterwards.
        if not experts.listed.wait(min(cfg.listing_timeout_s, cfg.total_timeout_s)):
            experts.stop()
            if cfg.require_expert_heads:
                raise JoinHydrationError(f"keyframe head listing did not complete within {cfg.listing_timeout_s:.0f}s")
            _emit(log, "experts", {"error": "listing_timeout", "armed_on_trunk_only": True})
        elif experts.report.listing_error and cfg.require_expert_heads:
            raise JoinHydrationError("keyframe head store unreachable: " + experts.report.listing_error)
        if cfg.experts_before_arm_s > 0:
            experts.wait(cfg.experts_before_arm_s)
        with experts._lock:
            snapshot = ExpertHydrationReport(**{k: v for k, v in experts.report.__dict__.items()})
        if not cfg.version_clock:
            check_fleet_step_evidence(cfg.fleet_step, snapshot, tolerance=cfg.step_tolerance)
    elif cfg.require_expert_heads:
        raise JoinHydrationError("MESH_JOIN_REQUIRE_EXPERT_HEADS=1 but no keyframe head source is configured")
    result = JoinHydrationResult(trunk=trunk, experts=experts, fleet_step=cfg.fleet_step)
    _emit(log, "armed", result.receipt_summary())
    return result


def hydrate_lr_schedule(saved, args, *, validate, seed) -> None:
    """Restore B19 LR state from a lambda join pack before any LR consumer.

    The incumbent's real clock, B18 fired pairs and live multiplier travel
    together; no synthetic local-step clock is manufactured during hydration.
    """
    if saved is None:
        raise JoinHydrationError("lambda_v2 join pack is missing token_lr state")
    error = validate(saved, args)
    if error is not None:
        raise JoinHydrationError(error)
    seed(saved)
    args._lambda_last_lr = saved.get("last_effective_lr")
