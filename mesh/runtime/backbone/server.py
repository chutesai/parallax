"""The backbone server: regional aggregator, mailbox, and cross-region hop.

Runs on CPU-only, publicly reachable hosts -- one per region. It is the only
process in a Mesh fleet that accepts inbound connections, and the only one
that carries cross-region bytes.

Round lifetime
--------------
    Contribute (trainers, region-local)
        -> local Accumulator
    region complete OR deadline
        -> ship the region partial to the round's COMMITTER
    committer holds every region's partial (or hits the deadline)
        -> combine, form the weighted mean, COMMIT
    FetchResult (trainers, and non-committer backbones)
        -> the committed bytes, identical for everyone

Why one committer per round
---------------------------
Deadlines make independent commits dangerous: if Relay_c closed a round on
timeout while Relay_d was still waiting for a straggler, the two would commit
DIFFERENT means and their halves of the fleet would silently hold different
references from then on. So each round has exactly one committer, chosen by a
stable hash of the round key -- deterministic on every node, no election, and
spread evenly across backbones so neither becomes the bottleneck. Everyone
else fetches what the committer decided.

Straggler policy
----------------
A round commits without a late participant rather than stalling the fleet.
Nothing is lost when that happens: the plane semantics keep the un-merged
delta in (param - reference), so it simply re-offers on the next round. That
is the same error-feedback contract the tree planes already rely on, which is
why "commit without you" is safe here and would not be safe for a mailbox
item -- those are stored until consumed.

Assignment finality and lane fences (2026-09-07, R1/R2 of the post-start012
review; mesh/runtime/assignment_finality.py is the shared contract)
--------------------------------------------------------------------
ActivateAssignment accepts ``at_step`` under the FIRST available finality source:
a finalized fleet-checkpoint step visible on this relay (B13b, unchanged), an
assignment-finality CERTIFICATE head (``assignment_finality:slot=<S>``, verified
against this relay's own ``finality_attest:node=*`` heads and, for an adoption,
the adopter's evidence frontier), or genesis finality at step 0. Every real
PENDING->ACTIVE flip records the kind used in ``assignment_activated:slot=<S>``.
A PENDING-fenced or promotion-retired composer (or its node) is refused on EVERY
write lane -- Contribute (expert evidence and the scalar/tree planes), Deliver/
PublishState (state + evidence mail), TrunkSubmitEnvelope/TrunkOffer (trunk home
intake, node-keyed), ClaimLease/PublishBundle (indexer lane, node-keyed) -- except
a holder retired COOPERATIVELY (a ``holder_drained:slot=<S>`` head stands), which
keeps its learner lanes. Per-node last-accepted-write timestamps per lane are kept
in memory and served as synthesized, non-durable ``relay_progress:node=<N>`` heads
through GetPromotionHeads (the coordinator's hung-owner progress signal).

  MESH_ASSIGNMENT_FINALITY_SOURCES   checkpoint,certificate,genesis (default all;
                                     "checkpoint" alone = the pre-R1 relay rule;
                                     MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE=0 still
                                     disables the whole fence for drills)
  MESH_ASSIGNMENT_FINALITY_MAX_LAG_STEPS  (96) certificate staleness bound vs this
                                     relay's newest attestation head
  MESH_ASSIGNMENT_LANE_FENCES=1|0    (1) the per-lane fences above; 0 = only the
                                     pre-R2 state-publish/keyframe fences
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent import futures
from dataclasses import dataclass, field

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.backbone.mailbox_homes import MailboxHomes
from mesh.runtime.backbone.aggregate import (
    Accumulator,
    GatherAccumulator,
    SparseRDAAccumulator,
    decode_sparse,
    ContributionIdentityChanged,
    DuplicateContribution,
    MergeError,
    combine_regions,
    decode_payload,
    encode_payload,
)
from mesh.runtime.backbone import blob_url as _blob_url
from mesh.runtime.backbone import csrda_wire
from mesh.runtime.backbone.csrda_merge import CsrdaAccumulator

from mesh.runtime import said_hooks as _said_hooks
logger = logging.getLogger(__name__)

_MAX_MESSAGE = 256 * 1024 * 1024
# Mailbox ids at or above this are pub/sub TOPICS, not composers. They are
# broadcast to every backbone rather than routed to one owner's region.
_TOPIC_SLOT_BASE = 1_000_000
# One-upload fan-out sentinel: "deliver to every registered composer of this
# run except the sender". The publisher ships ONE payload; the server writes
# one mailbox row per local member and relays ONCE to each peer region, which
# stores for its own members (relayed copies never re-fan). Added 2026-08-06:
# `send_state` was streaming the identical fold-state payload 23x from every
# owner -- the single largest avoidable upload on the expert plane.
_FANOUT_ALL_SLOT = _TOPIC_SLOT_BASE - 1
# Expert Version Log replication sentinel (EXPERT_VERSION_LOG.md §3.3): a
# PublishState frame forwarded to a peer relay rides the RelayDeliver leg
# with this dest; the receiving relay appends it to its own EVL and never
# fans it out, never stores a mailbox row, never re-forwards.
_EVL_PUBLISH_SLOT = _TOPIC_SLOT_BASE - 2


# expert_log append reasons that are a FINAL disposition of a frame (a
# retry cannot change them); any other non-appended reason (commit_timeout,
# commit_failed:..., ingest_busy, error) leaves the frame uncommitted.
_EVL_FINAL_APPEND_REASONS = frozenset({
    "duplicate", "unparseable", "run_mismatch", "term_regression", "equivocation",
})


def _evl_permanent_statuses():
    import grpc
    return frozenset({
        grpc.StatusCode.FAILED_PRECONDITION, grpc.StatusCode.INVALID_ARGUMENT,
        grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.UNAUTHENTICATED,
        grpc.StatusCode.UNIMPLEMENTED, grpc.StatusCode.OUT_OF_RANGE,
    })


_EVL_FORWARD_PERMANENT_STATUSES = _evl_permanent_statuses()


def _evl_reason_code(reason) -> str:
    """The bare code of an append failure reason ("commit_failed:<exc>" ->
    "commit_failed"). Refusal strings sent to publishers carry codes only:
    free exception text containing a terminal marker (e.g. "term_regression")
    would make classify_relay_nack read a retryable refusal as terminal and
    the owner would drop an uncommitted frame (Review round 5)."""
    return str(reason).split(":", 1)[0]


def _evl_plan_semaphore():
    """Concurrent SyncExperts plans per relay
    (``MESH_BACKBONE_EVL_MAX_CONCURRENT_PLANS``, default 32; <= 0 = no cap)."""
    try:
        cap = int(os.environ.get("MESH_BACKBONE_EVL_MAX_CONCURRENT_PLANS", "32") or 32)
    except ValueError:
        cap = 32
    return threading.BoundedSemaphore(cap) if cap > 0 else None


def _evl_sync_settle_max_lag() -> int:
    """Applier lag (rows) beyond which SyncExperts skips its settle wait."""
    try:
        return int(
            os.environ.get("MESH_BACKBONE_EVL_SYNC_SETTLE_MAX_LAG", "256") or 256
        )
    except ValueError:
        return 256


def _evl_blob_base_url() -> str:
    return _blob_url.blob_base_url()


def _evl_secure_link_md5(expires: int, uri: str, secret: str) -> str:
    return _blob_url.secure_link_md5(expires, uri, secret)


def _evl_blob_uri(cid: str) -> str:
    return _blob_url.blob_uri(cid)


def _evl_signed_blob_url(base_url: str, cid: str, *, now: float | None = None) -> str:
    return _blob_url.sign_blob_url(base_url, cid, now=now)


def _vpc_cidrs() -> tuple:
    import ipaddress as _ip

    raw = os.environ.get("MESH_BACKBONE_VPC_CIDRS", "10.0.0.0/8")
    nets = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            nets.append(_ip.ip_network(chunk, strict=False))
        except ValueError:
            continue
    return tuple(nets) or (_ip.ip_network("10.0.0.0/8"),)


def _is_vpc_endpoint(endpoint: str) -> bool:
    """True only for a literal IP inside MESH_BACKBONE_VPC_CIDRS (default
    10.0.0.0/8). Hostnames fail CLOSED: a prefix test let `10.evil`
    through (Review EVL r1 P1)."""
    import ipaddress as _ip

    ep = str(endpoint or "").strip()
    if ep.startswith("["):
        host = ep[1:].split("]", 1)[0]
    else:
        host = ep.rsplit(":", 1)[0] if ep.count(":") == 1 else ep
    try:
        addr = _ip.ip_address(host)
    except ValueError:
        return False
    return any(addr in net for net in _vpc_cidrs())
# Mail kinds that carry expert STATE artifacts (the ownership-fenced,
# EVL-ingested, keyframe-head-captured family). "state_keyframe" (A3) is
# a single keyframe frame the mailbox trimmer evicts LAST.
_STATE_KINDS = ("state", "state_batch", "state_keyframe")
_HEAD_RESTATE_KIND = "state_head_restate"   # expert_owner_hosts.HEAD_RESTATE_KIND
_STATE_FRAME_KINDS = ("state", "state_keyframe")
_EVL_DEFAULT_MAX_BYTES = 64 * 1024 * 1024
# What one PublishState stream may make a relay buffer when no scale profile
# seals a smaller item limit: no publication was ever unbounded on purpose.
_PUBLISH_STATE_CEILING_BYTES = 1024 * 1024 * 1024
# BlobStore.cid_of shape ("b2:" + 64 hex): FetchBlob refuses anything else
# before the store turns the digest into a path.
_CID_RE = re.compile(r"^b2:[0-9a-f]{64}$")
# Coordination-only consumers (fleet supervisors register as
# 900000+node_id, px/fleet_supervisor.py) exchange barrier/heartbeat
# messages by direct address and never poll the bulk mailbox -- exclude
# them from state/evidence fan-out.
_COORDINATION_CID_BASE = 900_000
# Mailbox ids that are not a composer's mailbox: the log sentinels just below
# one million and the pub/sub topic slots [1_000_000, 1_100_000).  Learner
# composer ids are leased below 990_000 or derived from the learner key
# (31 bits), so only this band is exempt from the Poll caller check.
_POLL_SHARED_SLOT_MIN = 990_000
_POLL_SHARED_SLOT_MAX = 1_100_000
_CHUNK = 4 * 1024 * 1024


def _group_by(items, key) -> dict:
    """{key(item): [items...]} (retirement rows grouped by their judged (node, term))."""
    out: dict = {}
    for item in items:
        out.setdefault(key(item), []).append(item)
    return out


class _LaneFenceUnavailable(RuntimeError):
    """The lane fence could not be established under continuous invalidation
    (epsilon r28 Review re-review #3): the write is REFUSED with a transient
    NACK (``lane_fence_unavailable``) rather than admitted on an obsolete tuple."""
# csrda durable-load share window (section 4): long enough to feed the
# fetch stampede that follows one commit, short enough that the payload
# bytes never linger (the RAM-TTL'd round / durable store carry them).
_CSRDA_LOAD_CACHE_TTL_S = 5.0
_CSRDA_LOAD_CACHE_MAX = 8
_LANE_BOUNDARY_RE = re.compile(r"(?:b|r)(\d+)(?:-pr)?$", re.I)


def lane_family(round_key: str) -> str:
    k = (round_key or "").lower()
    if k.startswith("csrda"):
        return "csrda"
    if "gdn2c" in k:
        return "gdn2c"
    if k.startswith("qb_"):
        return "qb"
    return k.split("-", 1)[0] or "other"


def lane_boundary(round_key: str) -> int | None:
    match = _LANE_BOUNDARY_RE.search(round_key or "")
    return int(match.group(1)) if match else None


def live_nodes_waiting(
    *,
    expected: set[int],
    arrived: set[int],
    last_boundary: dict[int, int],
    this_boundary: int | None,
    lag: int,
) -> list[int]:
    """Live nodes this round should still wait for.

    A node whose last contribution on this lane is more than `lag`
    boundaries behind cannot contribute this round (fetch-only trailer).
    Waiting 360s for them was aa30's A/B-missing 3/4 + 35k tok/s spiral.
    Never-seen nodes stay expected (startup).
    """
    missing = expected - arrived
    if this_boundary is None or int(lag) <= 0:
        return sorted(missing)
    wait = set()
    for node in missing:
        last = last_boundary.get(int(node))
        if last is None or int(this_boundary) - int(last) <= int(lag):
            wait.add(int(node))
    return sorted(wait)


def stable_index(key: str, modulus: int) -> int:
    """Deterministic bucket for a string, identical in every process.

    NOT `hash()`: Python randomizes string hashing per process unless
    PYTHONHASHSEED is pinned, so `hash()` would give each backbone a different
    committer for the same round -- two committers, two results, silent
    divergence. blake2b is stable across processes, hosts and releases.
    """
    if modulus <= 0:
        raise ValueError("modulus must be positive")
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % modulus


class StaleGenerationError(Exception):
    """A run id from a generation the relay no longer admits (b010 fix).

    Raised by _run() before ANY state creation; converted by _gen_gated
    into a terminal FAILED_PRECONDITION so stale clients stop retrying.
    """

    def __init__(self, run_id: str, live: str):
        self.run_id = run_id
        self.live = live
        super().__init__(f"stale_generation run={run_id} live={live}")


class ForeignRunError(StaleGenerationError):
    """A call named a run other than the ONE sealed run this relay serves.

    A relay whose run is open to the public (or that serves learners) answers for that run
    only: every rule it applies is read from that run's sealed object, so a call under any
    other run id would be judged by none of them, and every distinct id would cost the relay
    a run state.  Raised by _run() before anything is made; ``live`` carries the run served.
    """


def _gen_gated(fn):
    """Convert StaleGenerationError into a terminal gRPC status.

    Applied to every run-bearing RPC. Uses FAILED_PRECONDITION with a
    machine-parseable 'stale_generation:' detail; clients treat it as
    connection-terminal (never retried). Diagnostics are rate-limited
    per (generation, method): first occurrence logs, the rest count.
    """

    import inspect as _inspect

    _is_gen = _inspect.isgeneratorfunction(fn)

    def _abort(self, exc, context):
        if isinstance(exc, ForeignRunError):
            # counted in _run(); nothing of the caller's text is logged, kept or returned
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "not_this_relays_run")
        self._note_stale_reject(exc, fn.__name__)
        context.abort(
            grpc.StatusCode.FAILED_PRECONDITION,
            f"stale_generation:{exc.run_id}:live={exc.live}",
        )

    if _is_gen:
        # Streaming-RESPONSE handlers execute lazily: a stale raised
        # mid-iteration must still convert terminally (round-2 B1+).
        def wrapper(self, request_or_iterator, context):
            try:
                yield from fn(self, request_or_iterator, context)
            except StaleGenerationError as exc:
                _abort(self, exc, context)
    else:
        def wrapper(self, request_or_iterator, context):
            try:
                return fn(self, request_or_iterator, context)
            except StaleGenerationError as exc:
                _abort(self, exc, context)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


@dataclass
class Round:
    round_key: str
    numel: int
    dtype: str
    created_at: float
    # COMMIT clock (fix C): the terminal deadline every consumer chains
    # from (sweeper commit, TTL/stale eviction, eager prefetch). For the
    # dual-deadline lanes (csrda/gdn2c) it sits commit_lag past acceptance
    # and is ANCHORED to the round's common epoch, so a partial-created
    # committer round no longer restarts a fresh full clock (the mechanism
    # behind routine 2/4-contributor deadline commits).
    deadline: float
    local: object                      # Accumulator | SparseRDAAccumulator
    merge: str = "mean"
    # ACCEPTANCE clock (fix C): local contributions close (the region
    # freezes + ships its partial) here; 0.0 means "same as deadline"
    # (single-clock lanes, legacy constructors).
    accept_deadline: float = 0.0
    # Common wall-clock round birth: first contribution ANYWHERE. Set from
    # the local first fold, inherited from the partial wire's round_epoch,
    # min-updated as partials arrive -- never advanced. Wall clock (NTP,
    # +/- seconds) is fine against 45-90s commit lags; monotonic clocks
    # cannot cross hosts.
    epoch: float = 0.0
    peer_partials: dict = field(default_factory=dict)
    committed: bytes | None = None
    committed_weight: float = 0.0
    committed_contributors: int = 0
    included_digests: bytes = b""
    # monotonic instant the committed bytes became visible here (local commit
    # or committer pull). Basis for the committed-round RAM TTL.
    committed_ts: float = 0.0
    # True once the committed bytes are known to be in THIS relay's durable
    # store -- the precondition for evicting the round from RAM without
    # breaking the "a result served once is a promise" contract (FetchResult
    # falls through to the store for evicted keys).
    durable: bool = False
    partial_shipped: bool = False
    # True while a thread is computing this round's merge OUTSIDE the locks.
    # Late arrivals during that window are refused exactly as if the round
    # were already committed -- the sender keeps its delta (error feedback),
    # which is the documented behavior for a late contribution.
    committing: bool = False
    # Set by the fence op: this round lost the fence-vs-commit race and must
    # never commit. Checked in _fold (refuse contributions) and _try_commit.
    fenced: bool = False
    # csrda only (WSC_CSRDA_MERGE.md §3.3): once the regional partial is
    # serialized, the accumulator is FROZEN — later folds are refused (the
    # sender error-feeds, exactly like a late arrival) so every ship retry
    # carries identical bytes and the same-relay content-hash retry check
    # can never see a legitimate mismatch.
    partial_frozen: bool = False
    # csrda only: relay ids whose partials a commit attempt already ABSORBED
    # into `local`. They are popped from peer_partials at absorb (so a
    # persist-failure retry cannot double-absorb them into a false overlap
    # poison) but must keep counting toward the all-regions completion test.
    absorbed_partials: set = field(default_factory=set)
    # Extra wait when a deadline fires but missing nodes are still live.
    # aa27: +45s then commit-anyway still dropped A/B. Hold until the
    # grace window elapses; only then commit with whoever arrived.
    # aa29: one extend if they are STILL live after the first grace
    # (B's CSRDA contribute routinely landed just past 180s).
    live_grace_used: bool = False
    live_grace_until: float = 0.0
    live_grace_extended: bool = False
    # csrda only: content hash per source relay, recorded when its partial
    # is STORED and kept for the round's whole life (live, absorbed, or
    # terminal). The frozen-partial conflict contract -- same relay, same
    # hash = retry; different hash = conflict -- must not depend on the
    # server-wide hash FIFO, which can evict under churn. Bounded by R-1
    # entries per round.
    partial_hashes: dict = field(default_factory=dict)
    ready = None  # threading.Event, set in __post_init__
    lock = None   # threading.Lock, set in __post_init__

    def __post_init__(self) -> None:
        self.ready = threading.Event()
        # Per-round: absorbing a contribution or merging THIS round must never
        # stall Poll/Deliver/Health or any other round. Holding the run-wide
        # lock for a multi-hundred-MB merge froze both backbones for ~2 min at
        # the first outer sync (step ~72), starved the supervisor heartbeat
        # mailbox, and the fleet killed itself on peer staleness. Measured:
        # 2026-08-04 22:50:18 -> 22:54:23, SIGTERM at 22:53:53.
        self.lock = threading.Lock()


class TimedRLock:
    """An RLock that measures how long callers wait for and hold it.

    Exists because the 2026-08-04 fleet suicide was invisible until
    reconstructed from log GAPS: the run lock was held for minutes and no
    metric said so. Wait and hold times surface in Health as
    `<name>_wait_ms_max` / `<name>_hold_ms_max` / `<name>_holds_over_500ms`,
    and any outermost hold above the threshold logs the acquiring function so
    the offender names itself instead of being inferred from silence.

    Only the OUTERMOST acquisition is timed -- re-entrant holds are one hold.
    """

    _WARN_HOLD_S = 0.5

    def __init__(self, name: str) -> None:
        self._lock = threading.RLock()
        self._name = name
        self._local = threading.local()
        self.stats_lock = threading.Lock()
        self.stats = {
            f"{name}_wait_ms_max": 0.0,
            f"{name}_hold_ms_max": 0.0,
            f"{name}_holds_over_500ms": 0.0,
        }

    def __enter__(self):
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            started = time.monotonic()
            self._lock.acquire()
            waited = time.monotonic() - started
            self._local.acquired_at = time.monotonic()
            # sys._getframe is a few hundred ns; only paid on the outermost
            # acquire, and it is what lets a slow hold name its caller.
            self._local.site = sys._getframe(1).f_code.co_name
            with self.stats_lock:
                key = f"{self._name}_wait_ms_max"
                self.stats[key] = max(self.stats[key], waited * 1e3)
        else:
            self._lock.acquire()
        self._local.depth = depth + 1
        return self

    def __exit__(self, *exc):
        depth = self._local.depth = self._local.depth - 1
        if depth == 0:
            held = time.monotonic() - self._local.acquired_at
            site = self._local.site
            with self.stats_lock:
                key = f"{self._name}_hold_ms_max"
                self.stats[key] = max(self.stats[key], held * 1e3)
                if held >= self._WARN_HOLD_S:
                    self.stats[f"{self._name}_holds_over_500ms"] += 1.0
            if held >= self._WARN_HOLD_S:
                logger.warning(
                    "%s held for %.0f ms by %s -- every RPC on this run "
                    "queued behind it",
                    self._name, held * 1e3, site,
                )
        self._lock.release()
        return False


@dataclass
class MailboxItem:
    sequence: int
    header: pb.Header
    payload: bytes
    stored_at: float


def _mail_sequence_floor() -> int:
    """First sequence a NEW mailbox hands out: wall-clock milliseconds.

    51f5 2026-09-03 23:25Z-23:50Z: every relay restart re-created each
    composer's mailbox with ``next_sequence = 1`` unless rows of that
    composer had survived on disk (evidence rows live ~2 min, so after a
    quiet stop none had). Trainers keep their cursor (last sequence seen,
    thousands) and their ``ack_through`` across the restart: the relay
    filtered every new row (``seq > cursor`` false) and the next poll's
    ack DELETED them (``seq <= ack_through``). Owners received zero
    evidence, stopped folding and publishing, and consumer staleness
    climbed fleet-wide -- silently, with polls succeeding. A wall-clock
    floor keeps sequences monotonic across restarts with no persisted
    counter to lose: a stale cursor is always below it, and recovery still
    bumps above any surviving row. uint64 on the wire; no consumer does
    arithmetic on sequences (they are cursors and file names only)."""
    return max(1, int(time.time() * 1000.0))


@dataclass
class Mailbox:
    composer_id: int
    items: "OrderedDict[int, MailboxItem]" = field(default_factory=OrderedDict)
    next_sequence: int = field(default_factory=_mail_sequence_floor)
    seen_keys: "OrderedDict[str, int]" = field(default_factory=OrderedDict)
    waiters: int = 0
    # Running payload total, maintained at every add/evict/ack. Health used
    # to recompute this by walking every item of every mailbox under the run
    # lock -- O(items) inside the hottest lock on the server, purely for a
    # gauge.
    nbytes: int = 0
    arrival = None

    def __post_init__(self) -> None:
        self.arrival = threading.Condition()


@dataclass
class Member:
    composer_id: int
    node_id: int
    weight: float
    region: str
    last_seen: float
    # Recovered members stay for mailbox routing. They must not count as
    # expected contributors: a prior generation's extra node_id made every
    # live round wait out its deadline (4 boxes, 5 recovered ids → 1/5).
    # live also ages OUT (GLOBAL_FLEET_PLAN.md §2c, user directive
    # 2026-08-27): a member silent past MESH_BACKBONE_MEMBER_EJECT_S is
    # EJECTED (live=False — out of expected/known and state fanout); any
    # later contact heals it. A blip self-heals; a vanished ephemeral
    # learner stops pinning rounds and mailbox bytes.
    live: bool = True
    # Retired by a committed promotion (B5): never expected, never
    # healed, never re-registered under this run.
    retired: bool = False
    # Set when this row's Register was last forwarded to peer relays.
    last_propagated: float = 0.0
    # Disk-recovered members (relay restart) must NOT be touch-healed
    # (Review final-round #2): only a fresh Register proves the box is a
    # live participant of THIS incarnation; an ordinary RPC healing a
    # recovered row let one contributor complete rounds alone right
    # after relay recovery.
    recovered: bool = False


def _member_eject_s() -> float:
    """Silence beyond this ejects a member; <=0 disables aging."""
    try:
        return float(
            os.environ.get("MESH_BACKBONE_MEMBER_EJECT_S", "900") or 900.0
        )
    except ValueError:
        return 900.0


def _dead_composer_s() -> float:
    """Silence beyond this retires a composer's mailbox; <=0 disables.

    Independent of ``MESH_BACKBONE_MEMBER_EJECT_S`` (which only flips
    ``live=False`` and leaves mailboxes in place). Read live from the env
    so a kill switch does not require reconstructing the servicer.
    """
    try:
        return float(
            os.environ.get("MESH_BACKBONE_DEAD_COMPOSER_S", "600") or 600.0
        )
    except ValueError:
        return 600.0


def _join_and_release(chunks: list) -> bytes:
    """Concatenate stream chunks and drop the list immediately.

    In-flight Deliver/RelayDeliver workers otherwise pin both ``chunks``
    and the joined ``payload`` for the rest of the call (2026-09-20:
    ~900 parked Deliver workers, 2x payload each).
    """
    payload = b"".join(chunks)
    chunks.clear()
    return payload


def _mailbox_retired_error(dest: int, horizon: float) -> str:
    """Ack error the evidence client classifies as drop-not-fatal."""
    return (
        f"mailbox_retired: composer {int(dest)} has no liveness for "
        f"{int(horizon)}s"
    )


@dataclass
class Barrier:
    barrier_key: str
    entries: dict = field(default_factory=dict)
    released = None
    creator: str = ""       # the verified caller that named it (where learners are served)
    touched: float = 0.0    # monotonic time of the last call that named it

    def __post_init__(self) -> None:
        self.released = threading.Event()


class RunState:
    """Everything the backbone tracks for one training run."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        # Set by the generation sweeper when this state is dropped: an RPC
        # holding a pre-drop reference must not mutate/persist/succeed.
        self.retired = False
        # Composers permanently retired by a committed promotion (B5
        # activation): populated lazily from the store, NACKed at
        # Register, immune to touch-healing.
        self.retired_composers: set[int] = set()
        self.retired_loaded = False
        self.lock = TimedRLock("state_lock")
        self.members: dict[int, Member] = {}
        self.world_size = 0
        # Nodes, not composers. Round completion is judged per node, so its
        # readiness guard must be too -- see `_region_complete`.
        self.node_count = 0
        # Latched once the full advertised fleet has been seen together
        # (Review re-review-2 #7): the `known < node_count` completion
        # guard exists for BOOT (half-registered fleets must not
        # early-commit); after the latch, member EJECTION may legally
        # shrink the live set and completion follows the survivors
        # instead of waiting every round out to its deadline.
        self.completion_boot_passed = False
        self.membership_epoch = 0
        self.rounds: "OrderedDict[str, Round]" = OrderedDict()
        # Terminality tombstones: keys of rounds that left `rounds` (evicted
        # after commit, or evicted expired-uncommitted). A late contribution
        # must NEVER recreate such a key -- the recreated round would commit
        # a SECOND, different result under a key peers may already have
        # applied. Bounded FIFO; a collision after 65k rounds merely
        # restores pre-tombstone behavior for one stale key.
        self.retired_round_keys: "OrderedDict[str, bool]" = OrderedDict()
        self.mailboxes: dict[int, Mailbox] = {}
        self.barriers: dict[str, Barrier] = {}
        # (lane_family, node_id) -> last contributed boundary. Used to
        # stop waiting for a trailer that is many rounds behind.
        self.lane_last_boundary: dict[tuple[str, int], int] = {}

    def mailbox(self, composer_id: int) -> Mailbox:
        with self.lock:
            box = self.mailboxes.get(composer_id)
            if box is None:
                box = Mailbox(composer_id=int(composer_id))
                self.mailboxes[int(composer_id)] = box
            return box

    def regions(self) -> set[str]:
        with self.lock:
            return {m.region for m in self.members.values()}

    def local_members(self, region: str) -> set[int]:
        with self.lock:
            return {
                cid for cid, m in self.members.items() if m.region == region
            }


class BackboneServicer(pb_grpc.BackboneServicer):
    dyn_enable = False
    dyn_run_object = None

    def __init__(self, config, *, dyn_enable=None, dyn_dispatcher=None, dyn_max_concurrency=16) -> None:
        import uuid as _uuid

        self.config = config
        # Preserve the explicit CLI/config instance mode at every legacy seam.
        # Resolve it before constructing stores, workers or optional collectors.
        self.dyn_enable = bool(getattr(config, "dyn_enable", False)) or (
            bool(dyn_enable) if dyn_enable is not None else os.environ.get("MESH_DYN_ENABLE", "0") == "1")
        if self.dyn_enable and any(os.environ.get(k) == "1" for k in
                                  ("MESH_INDEXER_FAA", "MESH_ROUTER_FAA")):
            from mesh.runtime.indexer_faa_authority import faa_legacy_token_refused
            faa_legacy_token_refused(dyn_enable=True)
        # Relay cadence scaling (PHASE_TRANSITION.md 2.8, WP F): the
        # seconds constants below (csrda commit deadline, live-commit
        # grace, the never-born envelope) are multiplied by the fleet's
        # measured step period over the sealed reference, fed by the
        # per-box step heartbeats (mesh/runtime/backbone/cadence.py).
        from mesh.runtime.backbone.cadence import CadenceEstimator
        self.cadence = CadenceEstimator.from_env()
        self._cadence_logged = 1.0
        # B3 relay contract: fresh per-PROCESS identity so clients detect
        # a Python relay restart behind an intact pxp2p sidecar, plus a
        # monotonic sweep heartbeat the O(1) Ping reports (a live process
        # with a stale sweep is the b010 half-wedge signature). ONE
        # identity per process: Ping, the fabric /serving registration,
        # and every fenced reply envelope must all report the SAME uuid
        # or requesters cannot correlate the three probes.
        try:
            from mesh.runtime.fabric.serving import SERVING_UUID as _srv_uuid

            self.serving_uuid = _srv_uuid
        except Exception:  # noqa: BLE001 - identity must never block boot
            self.serving_uuid = _uuid.uuid4().hex
        self._started_mono = time.monotonic()
        self._last_sweep_mono = time.monotonic()
        self.region = config.region
        self.peers: list[str] = list(config.peers)
        # VPC-only relay<->relay legs (EXPERT_VERSION_LOG.md C3,
        # [[syncer-private-vpc-always]]): with MESH_BACKBONE_VPC_ONLY=1
        # every --peer host must be a private VPC address or the relay
        # refuses to START -- a public peer leg would push every
        # replicated state byte over the public internet. Refusal is
        # SystemExit (not an exception a supervisor loop would retry
        # blindly): the launch line is wrong, not the network.
        self.vpc_self_endpoint = os.environ.get(
            "MESH_BACKBONE_VPC_SELF", ""
        ).strip()
        self._vpc_only = os.environ.get("MESH_BACKBONE_VPC_ONLY", "0") == "1"
        if self._vpc_only:
            for ep in [*self.peers, self.vpc_self_endpoint]:
                if not ep:
                    continue
                if not _is_vpc_endpoint(ep):
                    raise SystemExit(
                        f"MESH_BACKBONE_VPC_ONLY=1: peer {ep} is not a "
                        f"private VPC address (CIDRs {_vpc_cidrs()})"
                    )
            if not os.environ.get("MESH_BACKBONE_CSRDA_RELAYS", "").strip():
                raise SystemExit(
                    "MESH_BACKBONE_VPC_ONLY=1 requires the fleet relay pin "
                    "(MESH_BACKBONE_CSRDA_RELAYS) so the backbone identity "
                    "set is the trainers' public set, never the VPC peers"
                )
        # Canonical, sorted list of every backbone including this one. Both the
        # committer choice and the region-combination order derive from it, so
        # it MUST be identical on every backbone -- validated at startup.
        # `backbone_self` is THIS relay's entry in that set: the VPC address
        # when MESH_BACKBONE_VPC_SELF is set (peers list us by it, so the
        # sorted set only agrees fleet-wide if our own entry is the VPC one),
        # else the trainer-facing --self. `self_endpoint` stays the public
        # trainer-facing address; every identity test against the backbone
        # set (committer election, assignment authority, partial origins)
        # uses `backbone_self`.
        self.self_endpoint = config.self_endpoint
        # LOGICAL relay identity vs TRANSPORT address (ops Review C3 blocker):
        # the backbone set, the csrda topology digest, committer election,
        # partial origins and the Register `peer_backbones` advertisement
        # all use the trainer-facing PUBLIC endpoints -- exactly the set
        # trainers pin in MESH_BACKBONE_CSRDA_RELAYS -- never the --peer
        # transport address. With VPC-only peers (--peer 10.x=<region>) the
        # relay reads that same env to learn every relay's public identity
        # and maps identity -> transport only when DIALING (`_peer_stub`).
        # Without the env (legacy public-peer launch) the set is the old
        # sorted({--self, *--peer}) and the map is empty: byte-identical.
        self._transport_for: dict[str, str] = {}
        self.backbone_self, self.backbones = self._logical_backbones(config)
        # csrda topology authority check (WSC_CSRDA_MERGE.md section 3.3):
        # clients carry the fleet-agreed relay-set digest; a relay whose own
        # backbone set disagrees refuses the lane rather than electing itself
        # a second committer. Logged so operators can diff relays at a glance.
        self._topology_digest = csrda_wire.topology_digest(self.backbones)
        logger.info(
            "backbone topology digest %#x over %s dest_split_home=%s",
            self._topology_digest, self.backbones, self._dest_split_home(),
        )
        self._runs: dict[str, RunState] = {}
        self._runs_lock = threading.RLock()
        self._peer_channels: dict[str, grpc.Channel] = {}
        # Dedicated per-(endpoint, lane) channels (_peer_stub ``lane``).
        self._peer_lane_channels: dict[tuple, grpc.Channel] = {}
        # Relay-to-relay caller authentication (sealed relay policy only):
        # signing wrappers over the peer channels and the peer id each
        # endpoint answered with.
        self._peer_signed_channels: dict[tuple, tuple] = {}
        self._peer_audience_cache: dict[tuple, tuple] = {}
        self._peer_lock = threading.RLock()
        self._metrics: dict[str, float] = {}
        self._metrics_lock = threading.Lock()
        self._lane_fence_gate = threading.Lock()   # epsilon r28: lane-fence single flight
        self._lane_fence_inflight: dict = {}       # run_id -> threading.Event of the refresh in flight
        self._lane_fence_invalid: set = set()      # explicitly invalidated runs: never served stale
        self._lane_fence_gen: dict = {}            # run_id -> invalidation generation
        self._lane_fence_cache = {}
        # csrda partial retry dedup: (run, round, relay) -> content hash.
        # Retained past commit (bounded FIFO) so late retries ack cleanly.
        self._csrda_partial_hashes: "OrderedDict[tuple, int]" = OrderedDict()
        # v16 defense-in-depth against partial re-ship amplification:
        # receiver-side digest dedupe for NON-csrda partials (csrda has
        # its own content-hash retry idempotence) and a sender-side hard
        # ship-once set that survives round eviction/recreation (the
        # per-Round partial_shipped latch dies with the object).
        self._partial_digests: "OrderedDict[tuple, bytes]" = OrderedDict()
        self._shipped_partial_rounds: "OrderedDict[tuple, bool]" = (
            OrderedDict()
        )
        # csrda no-shell result pulls: single-flight per key (section 4).
        self._csrda_pull_lock = threading.Lock()
        self._csrda_pulls_inflight: set = set()
        # Publish-round ("-pr", gdn2c prereduce) no-shell pulls: non-leader
        # regions never contribute to a publish round, so no local Round
        # shell exists to trigger the committer pull -- the key suffix
        # gates it instead. Rate-capped per key (bounded map) so a parked
        # fetcher re-pulls at ~2 Hz, not per poll iteration.
        self._pr_pull_next: "OrderedDict[tuple, float]" = OrderedDict()
        # csrda durable-load result share (section 4): the single-flight
        # loader parks followers, but each follower then performed its OWN
        # multi-hundred-MB store read once the flight cleared. The leader's
        # row is re-cached BRIEFLY instead so one read feeds every fetcher
        # of the same key. Terminal rows are immutable, so a hit can never
        # be stale-wrong; a missing row is never cached (a fresh commit must
        # become visible promptly). Guarded by _csrda_pull_lock.
        self._csrda_load_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        # csrda outbound partial bound (section 4): serialize+ship at most
        # this many partials concurrently; blobs are regenerated per ship
        # thread, never retained beyond it.
        self._csrda_ship_semaphore = threading.Semaphore(2)
        # csrda INBOUND partial bound (section 4): decoding a CSRP
        # materializes ~fragment-sized fp32 sums twice (parse + accumulator
        # rehydration); R-1 peer relays shipping/retrying concurrently must
        # queue on ONE slot rather than multiply that transient.
        self._csrda_partial_decode_semaphore = threading.Semaphore(1)
        # csrda per-origin admission rate: sliding 60s window of admitted
        # contribution stamps per (run, node). The store byte budget bounds
        # what retention can hold; this bounds how fast any ONE origin can
        # pour rounds at the relay in the first place (atlas-h valve).
        self._csrda_admission_lock = threading.Lock()
        self._csrda_admission: dict[tuple, deque] = {}
        self._stop = threading.Event()
        # Expert Version Log (EXPERT_VERSION_LOG.md Stage B): one log per
        # run, created lazily on first ingest/serve, closed at shutdown
        # BEFORE the store. Each peer's outbox (evl_forward.py) sends and
        # retries the peer-forward legs (a peer's NACK is terminal);
        # anti-entropy (root exchange + tail pull over the VPC peers) is the
        # safety net that makes forwarding a fast path rather than a
        # correctness requirement. Bounded: a peer down for hours must not
        # pin RAM (overflow becomes a targeted catch-up, never a drop).
        self._evl: dict[str, object] = {}
        self._evl_lock = threading.Lock()
        # Per-peer forward outboxes (evl_forward.py; b134 relay_a), built
        # lazily on the first leg for a peer.
        self._evl_outboxes: dict = {}
        self._evl_outbox_lock = threading.Lock()
        self._evl_plan_sem = _evl_plan_semaphore()
        self._evl_wake = threading.Event()
        self._evl_thread = None
        self.store = (
            BackboneStore(
                config.store_path,
                mailbox_ttl_s=config.mailbox_ttl_s,
                round_ttl_s=config.round_ttl_s,
            )
            if config.store_path
            else None
        )
        if self.store is not None:
            recovery_threads = os.environ.get("MESH_BACKBONE_RECOVERY_THREADS", "").strip()
            if recovery_threads:
                # Recovery runs before serve() creates the RPC executor/listener.
                # A bounded startup team speeds the serial EVL replay without
                # giving each of the parked RPC workers its own native team.
                count = int(recovery_threads)
                if not 1 <= count <= 32:
                    raise ValueError("MESH_BACKBONE_RECOVERY_THREADS must be in [1,32]")
                import torch

                previous = torch.get_num_threads()
                recovery_started = time.monotonic()
                recovered = False
                try:
                    torch.set_num_threads(count)
                    self._recover()
                    recovered = True
                finally:
                    torch.set_num_threads(previous)
                    logger.info(
                        "backbone recovery native_threads=%d restored_threads=%d completed=%s elapsed_s=%.3f",
                        count, previous, recovered, time.monotonic() - recovery_started,
                    )
            else:
                self._recover()
        # RAP v3 (RELAY_AGGREGATED_PLANES.md): relay-aggregated planes.
        # Opt-in on the relay; without the env the rap_* deliver kinds are
        # refused loudly rather than silently mailboxed to nowhere.
        self.rap = None
        if os.environ.get("MESH_RAP_ENABLED", "0") == "1":
            from mesh.runtime.backbone.rap_server import RapCoordinator

            self.rap = RapCoordinator(self)
        self._last_cleanup = time.monotonic()
        # deferred retirements (Review round 4 #4): re-evaluated on their OWN thread
        # (_deferred_retire_loop; never the deadline sweeper -- one authority lookup
        # can take 5 s per block), first pass right after start (a restart must not
        # forget them), then every MESH_BACKBONE_DEFERRED_RETIRE_RETRY_S
        try:
            self._deferred_retire_retry_s = float(
                os.environ.get("MESH_BACKBONE_DEFERRED_RETIRE_RETRY_S", "30") or 30
            )
        except ValueError:
            self._deferred_retire_retry_s = 30.0
        if self._evl_enabled() and self.store is not None and self.peers:
            self._evl_thread = _mesh_threads.Thread(
                target=self._evl_anti_entropy_loop,
                name="backbone-evl-antientropy",
                daemon=True,
            )
            self._evl_thread.start()
            # Forwarding never waits on reconciliation (51f5 2026-09-04: an
            # outbox drained from this loop forwarded 16 legs in 20 min):
            # each peer's outbox has its own sender threads.
        # Canonical trunk chains (M0, trunk_chain.py): one per run, built
        # lazily from MESH_TRUNK_GENESIS_FILE on first use or registered
        # by the embedding process/tests. Their rounds close on the sweep.
        self._trunk_lock = threading.RLock()
        self._trunk_chains: dict = {}
        # Trunk HOME (S3, trunk_home.py): built lazily on the first Trunk*
        # home RPC; needs the durable store. Torch-free.
        self._trunk_home = None
        self._trunk_auth_verifier = None
        self._sweeper = _mesh_threads.Thread(
            target=self._sweep_loop, name="backbone-sweeper", daemon=True
        )
        self._sweeper.start()
        self._deferred_retire_thread = _mesh_threads.Thread(
            target=self._deferred_retire_loop, name="backbone-deferred-retire", daemon=True
        )
        self._deferred_retire_thread.start()
        if self.dyn_enable:
            from .dyn_service import configure_servicer
            try:
                configure_servicer(self, dyn_dispatcher, max_concurrency=dyn_max_concurrency)
            except Exception:
                self.shutdown()
                raise

    def _recover(self) -> None:
        """Rehydrate durable state after a restart.

        Mailbox items are real work and MUST come back. Committed results come
        back too, because a result already served is a promise: recomputing it
        could hand different bytes to nodes that had not fetched yet, and the
        fleet would split with nothing raising.
        """
        from mesh.runtime.fleet_generation import (
            live_fleet_generation,
            run_id_matches_generation,
        )

        _live = live_fleet_generation()
        recovered_items = recovered_runs = 0
        for run_id in self.store.runs():
            if _live and not run_id_matches_generation(run_id, _live):
                # Stale-generation rows never rehydrate (b010 fix); the
                # sweeper's store purge removes them permanently.
                self._record("recover_skipped_stale_runs")
                continue
            _only = self._only_run_served()
            if _only and str(run_id) != _only:
                # rows of another run in the store of a relay that serves one sealed run
                self._record("recover_skipped_foreign_runs")
                continue
            state = self._run(run_id)
            if self._evl_enabled():
                # An EVL-only run (log rows, no rounds/mail) must come back
                # too, or anti-entropy skips it until a client RPC recreates
                # the run (Review EVL r2 P1).
                self._evl_for(run_id)
            for member in self.store.load_members(run_id):
                state.members[member["composer_id"]] = Member(
                    composer_id=member["composer_id"],
                    node_id=member["node_id"],
                    weight=member["weight"],
                    region=member["region"],
                    last_seen=time.monotonic(),
                    live=False,
                    recovered=True,
                )
                state.world_size = max(state.world_size, member["world_size"])
            # Do not count recovered (not-yet-re-registered) members toward
            # completion. The previous "len(unique recovered node ids)"
            # inflated the guard above the live fleet and every round sat
            # until its deadline.
            state.node_count = 0
            # Restore round terminality: every persisted key (committed or
            # tombstoned) is retired -- late contributions must not recreate
            # it, fences must keep holding, and committed results stay
            # fetchable via the FetchResult store fallthrough.
            for round_key in self.store.round_keys(run_id):
                state.retired_round_keys[round_key] = True
            while len(state.retired_round_keys) > 65536:
                state.retired_round_keys.popitem(last=False)
            # aa15: same run_id (c32-e160-1m) across generations left
            # ~100k mailbox rows in RAM. Poll then tried to hex-encode
            # pages of stale expert evidence onto fabric gossip, POST
            # /publish Broken-pipe'd, cursors never advanced, and new
            # step heartbeats sat at the tail unread (governor BLIND).
            # Topic mail is coordination (fresh-only). Expert mail older
            # than MAIL_RECOVER_MAX_AGE is from a dead generation.
            # Always keep next_sequence / seen_keys so new Deliver
            # continues the sequence and trainers with cursor 0 still
            # see the new tail.
            mail_horizon = time.time() - float(
                os.environ.get("MESH_BACKBONE_MAIL_RECOVER_MAX_AGE_S", "180")
                or 180
            )
            for composer_id, rows in self.store.load_mail(
                run_id, skip_payloads_from=_TOPIC_SLOT_BASE,
            ).items():
                box = state.mailbox(composer_id)
                skip_payloads = int(composer_id) >= _TOPIC_SLOT_BASE
                if skip_payloads:
                    self._sweep_topic_persisted(run_id, int(composer_id), rows)
                for row in rows:
                    box.next_sequence = max(
                        box.next_sequence, row["sequence"] + 1
                    )
                    if row["idem_key"]:
                        box.seen_keys[row["idem_key"]] = row["sequence"]
                    if skip_payloads:
                        continue
                    stored = float(row.get("stored_at") or 0.0)
                    if stored and stored < mail_horizon:
                        continue
                    header = pb.Header()
                    header.ParseFromString(row["header"])
                    box.items[row["sequence"]] = MailboxItem(
                        sequence=row["sequence"],
                        header=header,
                        payload=row["payload"],
                        stored_at=time.monotonic(),
                    )
                    box.nbytes += len(row["payload"])
                    recovered_items += 1
                self._prune_recovered_rap_consensus(state, box)
            recovered_runs += 1
        if recovered_items or recovered_runs:
            logger.info(
                "recovered %d mailbox item(s) across %d run(s) from %s",
                recovered_items, recovered_runs, self.config.store_path,
            )
            self._record("recovered_mail", float(recovered_items))

    # ------------------------------------------------------------- helpers --
    def _record(self, name: str, value: float = 1.0) -> None:
        with self._metrics_lock:
            self._metrics[name] = self._metrics.get(name, 0.0) + float(value)
        if "refused" in name or "rejected" in name or "dropped" in name: _said_hooks.relay_counted(self, name, value)

    def _note_stale_reject(self, exc: "StaleGenerationError", method: str) -> None:
        """First rejection per (stale-gen, method) logs; the rest count.

        The b010 wedge showed per-event WARNING logging at 4Hz is itself
        a hazard (logging-lock convoys). Aggregates flush at most once
        per 60s per key. NEVER called under an application lock.
        """
        if isinstance(exc, ForeignRunError):
            return      # counted where it was refused; a caller's text is neither a table key nor a log line
        key = (exc.run_id, method)
        if self._public_run_sealed() or self._serves_learners():
            # Where anyone can call, the run id of a refused call is the caller's own text: one
            # line and one entry per method, not per name a caller makes up.
            key = ("", method)
            exc = StaleGenerationError(str(exc.run_id)[:64], exc.live)
        now = time.monotonic()
        with self._metrics_lock:
            seen = getattr(self, "_stale_seen", None)
            if seen is None:
                seen = self._stale_seen = {}
            count, first_logged, last_flush = seen.get(key, (0, False, now))
            count += 1
            do_log = not first_logged
            do_flush = (now - last_flush) >= 60.0 and count > 1
            seen[key] = (0 if do_flush else count, True, now if do_flush else last_flush)
            if len(seen) > 512:
                seen.pop(next(iter(seen)))
        if do_log:
            logger.warning(
                "stale-generation rejected (terminal): run=%s live=%s method=%s"
                " (further rejections counted, aggregated every 60s)",
                exc.run_id, exc.live, method,
            )
        elif do_flush:
            logger.warning(
                "stale-generation rejections: run=%s method=%s count_60s=%d",
                exc.run_id, method, count,
            )

    def _logical_backbones(self, config) -> tuple[str, list[str]]:
        """(backbone_self, sorted backbones) by LOGICAL identity.

        Source of truth when set: MESH_BACKBONE_CSRDA_RELAYS (fallback
        MESH_BACKBONE_ENDPOINTS), the trainers' pinned relay list in
        ``name=host:port`` chunks (bare ``host:port`` accepted). --self
        must be one of them; every --peer transport endpoint that is not
        itself in the list must resolve, through its --peer region name,
        to a listed public endpoint (that mapping is what `_peer_stub`
        dials). Refuses to start on any inconsistency: a wrong topology
        would reject every csrda contribution fleet-wide.

        When MESH_BACKBONE_RELAY_IDS is set, committer identity is the
        relay id (Stage 1 hex peer id, A6-01) while ``backbones`` stays
        the public endpoint set so the topology digest is unchanged.
        [DECISION] The id pin is ``relay_id=region@host:port`` or
        ``relay_id=host:port``. This relay's own id binds
        MESH_BACKBONE_VPC_SELF when that is set, otherwise the public
        endpoint. A configured id set with no public pin, a self endpoint
        missing from the pin, or endpoint hints that are not the public
        set is a startup refusal (SystemExit), same class as a bad topology.
        """
        def _clear_ids() -> None:
            self._relay_identities = None
            self._relay_self_id = None

        def _bind_ids(public_set, self_ep) -> None:
            raw_ids = os.environ.get("MESH_BACKBONE_RELAY_IDS", "").strip()
            _clear_ids()
            if not raw_ids:
                return
            if not public_set:
                raise SystemExit(
                    "MESH_BACKBONE_RELAY_IDS is set but the public relay pin is empty"
                )
            from mesh.runtime.trunk_home_map import parse_relay_id_pin

            try:
                rows = parse_relay_id_pin(raw_ids)
            except ValueError as exc:
                raise SystemExit(f"MESH_BACKBONE_RELAY_IDS: {exc}") from exc
            endpoints = [row["endpoint"] for row in rows]
            if set(endpoints) != set(public_set) or len(endpoints) != len(public_set):
                raise SystemExit(
                    "MESH_BACKBONE_RELAY_IDS endpoint hints do not match the public relay pin"
                )
            by_endpoint = {row["endpoint"]: row["relay_id"] for row in rows}
            if self_ep not in by_endpoint:
                raise SystemExit(
                    f"--self {self_ep} has no relay id in MESH_BACKBONE_RELAY_IDS"
                )
            vpc_self = os.environ.get("MESH_BACKBONE_VPC_SELF", "").strip()
            bound: dict[str, str] = {}
            for row in rows:
                if row["endpoint"] == self_ep and vpc_self:
                    transport = vpc_self
                else:
                    transport = self._transport_for.get(row["endpoint"], row["endpoint"])
                if transport == row["relay_id"]:
                    raise SystemExit("transport hint collapsed onto a relay id")
                bound[row["relay_id"]] = transport
            self._transport_for.update(bound)
            self._relay_identities = tuple(sorted(by_endpoint.values()))
            self._relay_self_id = by_endpoint[self_ep]

        raw = (
            os.environ.get("MESH_BACKBONE_CSRDA_RELAYS", "").strip()
            or os.environ.get("MESH_BACKBONE_ENDPOINTS", "").strip()
        )
        if not raw:
            self_ep = config.self_endpoint
            _bind_ids([], self_ep)
            return self_ep, sorted({self_ep, *self.peers})
        by_name: dict[str, str] = {}
        public: list[str] = []
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            # The trainer's parse, verbatim: everything after the FIRST "=".
            name, endpoint = (
                chunk.split("=", 1) if "=" in chunk else ("", chunk)
            )
            endpoint = endpoint.strip()
            public.append(endpoint)
            if name.strip():
                by_name[name.strip()] = endpoint
        public_set = sorted(set(public))
        self_ep = config.self_endpoint
        if self_ep not in public_set:
            # STRICT under the VPC-only production launch (a wrong identity
            # there would reject every csrda contribution fleet-wide);
            # everywhere else (harnesses pin logical hostnames and bind a
            # loopback port, dev relays) fall back to the transport identity
            # with a loud warning. A relay-id pin does not take that fallback.
            if os.environ.get("MESH_BACKBONE_RELAY_IDS", "").strip():
                raise SystemExit(
                    f"--self {self_ep} is not in the pinned relay set "
                    f"{public_set} while MESH_BACKBONE_RELAY_IDS is set"
                )
            if os.environ.get("MESH_BACKBONE_VPC_ONLY", "0").strip() == "1":
                raise SystemExit(
                    f"--self {self_ep} is not in the pinned relay set "
                    f"MESH_BACKBONE_CSRDA_RELAYS={public_set}; the relay's "
                    "identity must be the trainer-facing endpoint the fleet pins"
                )
            logger.warning(
                "--self %s is not in the pinned relay set %s; using the "
                "transport identity (non-VPC launch) -- trainers pinning "
                "%s will compute a different backbone digest",
                self_ep, public_set, public_set,
            )
            _clear_ids()
            return self_ep, sorted({self_ep, *self.peers})
        region_endpoints = dict(getattr(config, "region_endpoints", {}) or {})
        region_of = {ep: region for region, ep in region_endpoints.items()}
        for transport in self.peers:
            if transport in public_set:
                self._transport_for[transport] = transport
                continue
            region = region_of.get(transport)
            identity = by_name.get(region) if region else None
            if not identity or identity == self_ep:
                raise SystemExit(
                    f"--peer {transport} (region {region!r}) has no public "
                    "identity in MESH_BACKBONE_CSRDA_RELAYS (need a "
                    "'<region>=<public host:port>' chunk for every VPC peer)"
                )
            if identity in self._transport_for:
                raise SystemExit(
                    f"two --peer transports map to relay identity {identity}: "
                    f"{self._transport_for[identity]} and {transport}"
                )
            self._transport_for[identity] = transport
        if len(set(self.peers)) != len(self.peers):
            raise SystemExit(f"duplicate --peer transport in {self.peers}")
        if len(public_set) != len(self.peers) + 1:
            raise SystemExit(
                f"MESH_BACKBONE_CSRDA_RELAYS lists {len(public_set)} relays "
                f"but this relay has {len(self.peers)} peers + itself; the "
                "sets must be identical fleet-wide (committer election)"
            )
        _bind_ids(public_set, self_ep)
        return self_ep, public_set

    def _transport_endpoint(self, endpoint: str) -> str:
        """Dial address for a LOGICAL backbone identity (public endpoint or
        relay id): the VPC --peer transport when mapped, else the endpoint
        itself. Under MESH_BACKBONE_VPC_ONLY an unmapped, non-private target
        is refused (fail closed): a relay must never fall back to dialing a
        public address for a relay<->relay leg. A relay id with no bound
        transport hint is refused the same way (B3.2.4: never dial by
        treating the id as an address)."""
        seats = self._seat_directory()
        if seats is not None and seats.is_seat(endpoint):
            # sealed legacy_trunk_home.relay_ids: a trunk relay identity is a seat NAME; the address is
            # the current holder key's address in the committed relay set (SeatUnresolved: unreachable)
            return seats.resolve(endpoint)
        identities = getattr(self, "_relay_identities", None) or ()
        if endpoint in identities:
            mapped = self._transport_for.get(endpoint)
            if not mapped or mapped == endpoint:
                self._record("vpc_only_public_dial_refused")
                raise RuntimeError(
                    f"refusing to dial relay id {endpoint}: no transport hint is bound"
                )
            if getattr(self, "_vpc_only", False) and not _is_vpc_endpoint(mapped):
                self._record("vpc_only_public_dial_refused")
                raise RuntimeError(
                    f"MESH_BACKBONE_VPC_ONLY=1: refusing to dial relay id {endpoint} "
                    "via a public address"
                )
            return mapped
        transport = self._transport_for.get(endpoint, endpoint)
        if (
            getattr(self, "_vpc_only", False)
            and transport == endpoint
            and endpoint not in self._transport_for
            and not _is_vpc_endpoint(endpoint)
        ):
            self._record("vpc_only_public_dial_refused")
            raise RuntimeError(
                f"MESH_BACKBONE_VPC_ONLY=1: refusing to dial {endpoint} "
                "(no VPC transport mapped for this relay identity)"
            )
        return transport

    def _seat_directory(self):
        """The trunk seat directory of this relay, or None when the run does not seal
        ``legacy_trunk_home.relay_ids`` (mesh.runtime.trunk_seats)."""
        cached = getattr(self, "_seat_directory_cached", None)
        if cached is not None:
            return cached[0]
        ro = self._sealed_run_object()
        if not isinstance(ro, dict):
            return None            # not attached yet: ask again later
        from mesh.runtime import trunk_seats as _seats
        directory = _seats.directory_from_env(ro, os.environ)
        self._seat_directory_cached = (directory,)
        return directory

    def _seat_self_relay_id(self) -> str:
        """Hex peer id of this relay's own node key ("" when the relay has no dynamic identity)."""
        disp = getattr(self, 'dyn_dispatcher', None)
        rt = getattr(getattr(disp, 'context', None), 'relay_runtime', None)
        peer = getattr(getattr(rt, 'node', None), 'peer_id', None)
        return bytes(peer).hex() if isinstance(peer, (bytes, bytearray)) else ""

    def _only_run_served(self) -> str:
        """The run id of the sealed run when this relay serves that run and no other: its run
        is open to the public (open admission or a relay policy sealed) or it serves learners.
        '' otherwise (no sealed run object, or a private run: as before)."""
        ro = self._sealed_run_object()
        if not isinstance(ro, dict):
            return ""
        rid = str(ro.get("run_id", "") or "")
        if not rid or not (self._public_run_sealed() or self._serves_learners()):
            return ""
        return rid

    def _run(self, run_id: str) -> RunState:
        """Get-or-create run state — GENERATION-GATED (b010 wedge fix).

        Every state-bearing RPC funnels here. Before this gate, only the
        fabric JOIN path NACKed stale generations; a lingering old-gen
        client's Poll/Contribute/Deliver re-created the RunState between
        250ms sweeps forever (the b010 'dropped stale-generation' spam
        loop). Admission is now decided HERE, fail-closed: a run id that
        does not match the live generation raises, the RPC layer converts
        it to a terminal FAILED_PRECONDITION, and the client retires the
        connection. Internal rehydrate paths filter before calling.
        """
        from mesh.runtime.fleet_generation import (
            live_fleet_generation,
            run_id_matches_generation,
        )

        # ONE RUN where the run is sealed and anyone can call: see ForeignRunError.  Checked
        # first, for every caller of this method (every call that touches run state asks here).
        only = self._only_run_served()
        if only and str(run_id) != only:
            self._record("foreign_run_refused")
            raise ForeignRunError(str(run_id)[:64], only)
        with self._runs_lock:
            # Check + create ATOMICALLY under the lock (round-2 B1+): a
            # generation flip between a separate check and the create
            # would admit a just-staled run. live_fleet_generation() is a
            # cached mtime read — cheap under the lock. Fail-closed even
            # for recovered/pre-drop states.
            live = live_fleet_generation()
            if live and not run_id_matches_generation(run_id, live):
                stale = True
            else:
                state = self._runs.get(run_id)
                if state is None:
                    state = RunState(run_id)
                    self._runs[run_id] = state
                return state
        self._record("stale_generation_rejected")
        raise StaleGenerationError(run_id, live)

    def _retired_composers(self, state: RunState) -> set:
        if not state.retired_loaded and self.store is not None:
            try:
                state.retired_composers |= self.store.load_retired_members(
                    state.run_id
                )
                state.retired_loaded = True
            except Exception:
                logger.exception("retired-member load failed")
        return state.retired_composers

    DRAINED_HEAD_UNKNOWN = "unknown"

    def _drained_handoff_head(self, run_id: str, block: int):
        """The ``holder_drained:slot=<block>`` head (heads live at the assignment
        authority; a mirror asks it). None = no head; ``DRAINED_HEAD_UNKNOWN`` =
        the lookup FAILED (a mirror could not reach the authority): the caller
        defers that block's retirement to a later pass instead of retiring a
        cooperative holder on a transient RPC failure (Review round 2 #5). A
        servicer without an authority configuration (a probe) reads locally."""
        import json as _json

        key = f"holder_drained:slot={int(block)}"
        try:
            rows = self._load_promotion_heads(run_id, [key])
        except Exception:  # noqa: BLE001 - the local store failed: unknown
            logger.exception("drained-handoff head lookup failed locally for %s block %s", run_id, block)
            return self.DRAINED_HEAD_UNKNOWN
        if not rows:
            try:
                authority = self._assignment_authority()
                mine = self.backbone_self
            except Exception:  # noqa: BLE001 - no authority configured: local answer stands
                authority = mine = None
            if authority and mine != authority:
                try:
                    st = self._peer_stub(authority)
                    state = st.GetPromotionHeads(
                        pb.PromotionHeadQuery(run_id=run_id, keys=[key]), timeout=5.0
                    )
                    rows = [(it.key, it.record_json) for it in state.items]
                except Exception:  # noqa: BLE001 - unknown: the caller defers, never retires blindly
                    logger.exception("drained-handoff head lookup failed at the authority for %s block %s", run_id, block)
                    return self.DRAINED_HEAD_UNKNOWN
        if not rows:
            return None
        try:
            head = _json.loads(rows[0][1])
        except (TypeError, ValueError):
            return None
        return head if isinstance(head, dict) and str(head.get("schema", "")) == "holder_drained:1" else None

    # -- durable deferred retirement (2026-09-12, Review round 4 #4) ------------
    def _deferred_ram(self) -> dict:
        """{run_id: {(block, parent_node, new_term): cids}} -- units whose DURABLE write
        failed (Review round 2 #2): kept in RAM until a later pass writes them (every
        pass re-defers what it cannot judge), so a store hiccup never drops the
        obligation before another block's activation moves the parent comparison.
        RAM only until then -- a process death in that window loses them exactly like
        the pre-durable code did; the metric ``retirements_deferred_ram`` counts it."""
        table = getattr(self, "_deferred_retirements_ram", None)
        if table is None:
            table = self._deferred_retirements_ram = {}
        return table

    def _deferred_retirements(self, run_id: str) -> list:
        """The deferred units of ``run_id``: the durable rows (store.retire_deferred;
        a store failure reads as none) plus the RAM units whose durable write failed."""
        out = []
        loader = getattr(self.store, "load_deferred_retirements", None)
        if loader is not None:
            try:
                out = list(loader(run_id))
            except Exception:  # noqa: BLE001 - never stops the retirement pass
                logger.exception("deferred retirement load failed for %s", run_id)
        for (block, parent_node, new_term), cids in list(self._deferred_ram().get(run_id, {}).items()):
            out.append({"block": int(block), "parent_node": int(parent_node), "new_term": int(new_term),
                        "cids": sorted(int(c) for c in cids), "created_at": 0.0, "ram": True})
        return out

    def _defer_retirement(self, run_id: str, block: int, cids, parent_node: int, new_term: int) -> bool:
        """True when the deferred unit is durable; False when it is only in RAM."""
        key = (int(block), int(parent_node), int(new_term))
        writer = getattr(self.store, "defer_retirement", None)
        try:
            if writer is None:
                raise RuntimeError("store without deferred retirement")
            writer(run_id, int(block), sorted(int(c) for c in cids), int(parent_node), int(new_term), time.time())
        except Exception:  # noqa: BLE001 - kept in RAM, re-written by the next pass that re-judges it
            logger.exception("deferred retirement write failed for %s block %s (kept in RAM)", run_id, block)
            self._deferred_ram().setdefault(run_id, {})[key] = set(int(c) for c in cids)
            self._record("retirements_deferred_ram")
            return False
        self._deferred_ram().get(run_id, {}).pop(key, None)
        return True

    def _clear_deferred_retirements(self, run_id: str, units) -> None:
        """Forget judged deferred units ``[(block, parent_node, new_term)]`` (durable
        rows and RAM alike) -- called only AFTER their retirement rows are durable (or
        they were exempted / superseded): a crash before the clear re-judges them
        idempotently, never loses the obligation."""
        ram = self._deferred_ram().get(run_id, {})
        clearer = getattr(self.store, "clear_deferred_retirement", None)
        for block, parent_node, new_term in units:
            ram.pop((int(block), int(parent_node), int(new_term)), None)
            if clearer is None:
                continue
            try:
                clearer(run_id, int(block), int(parent_node), int(new_term))
            except Exception:  # noqa: BLE001 - a stale unit is re-judged (idempotently) next pass
                logger.exception("deferred retirement clear failed for %s block %s", run_id, block)

    def _retry_deferred_retirements(self) -> None:
        """Re-evaluate every DURABLY deferred retirement unit: the drained-head
        lookup failed on an earlier pass -- possibly before a restart, which used
        to forget the RAM-only deferral (Review round 4 #4). Called by
        _deferred_retire_loop (its own thread) right after start (the reload) and
        then every MESH_BACKBONE_DEFERRED_RETIRE_RETRY_S (30 s); a unit whose
        lookup still fails is kept and logged, never retired blindly."""
        if self.store is None:
            return
        loader = getattr(self.store, "load_deferred_retirement_runs", None)
        runs = set()
        if loader is not None:
            try:
                runs |= set(loader())
            except Exception:  # noqa: BLE001
                logger.exception("deferred retirement scan failed")
        runs |= {run_id for run_id, units in self._deferred_ram().items() if units}
        for run_id in sorted(runs):
            self._retire_outgoing_holders(str(run_id))

    def _deferred_retire_loop(self) -> None:
        """The deferred-retirement re-evaluation thread: first pass 0.25 s after
        start, then every MESH_BACKBONE_DEFERRED_RETIRE_RETRY_S, until shutdown.
        Its own thread on purpose (Review round 3 #2): a pass may spend up to 5 s per
        block asking an unresponsive authority, which must never delay the deadline
        sweeper's round closes, membership aging, RAP ticks or trunk deadlines."""
        wait_s = 0.25
        while not self._stop.wait(wait_s):
            wait_s = float(self._deferred_retire_retry_s)
            try:
                self._retry_deferred_retirements()
            except Exception:  # noqa: BLE001 - one pass, one log line
                logger.exception("deferred retirement pass failed")

    def _retire_outgoing_holders(self, run_id: str) -> bool:
        """True when the retirement work COMPLETED or was DURABLY DEFERRED;
        False when it could not be computed (the mirror must not memoize)."""
        """B5 activation: permanently retire the OUTGOING holder's
        composers for the slots the newly-ACTIVE record remapped. The
        state fence already blocks their publications; this removes them
        from csrda expected sets and blocks the zombie heal/re-register
        path (adoption-agent contract: without it, post-transition rounds
        wait on the dead owner until the eject horizon — or forever if a
        zombie keeps touching its liveness clock)."""
        if self.store is None:
            return True
        active_json, _pending = self.store.load_assignments(run_id)
        if not active_json:
            return True
        resolved = []   # judged durable units, cleared once their retirement is durable
        all_durable = True   # False when any obligation of this pass lives only in RAM
        try:
            import json as _json

            from mesh.runtime.owner_assignment import (
                OwnerAssignment,
                identity_assignment,
            )

            act = OwnerAssignment.from_json_dict(_json.loads(active_json))
            parent_json = self.store.load_assignment_json_by_digest(
                run_id, str(act.prev_digest)
            )
            if parent_json:
                parent = OwnerAssignment.from_json_dict(
                    _json.loads(parent_json)
                )
            else:
                parent = identity_assignment(
                    run_id=str(act.run_id),
                    generation=str(act.generation),
                    owner_modulus=int(act.owner_modulus),
                    node_span=int(act.node_span),
                )
                from mesh.runtime.owner_assignment import assignment_digest

                if assignment_digest(parent) != str(act.prev_digest):
                    return False  # unknown parent: nothing safe to compute
            moved_holders = {
                int(parent.holder_of(slot)): int(act.holder_of(slot))
                for slot in range(int(act.owner_modulus))
                if not act.is_retired(slot // max(1, int(act.node_span)))
                and int(act.holder_of(slot)) != int(parent.holder_of(slot))
            }
            if moved_holders and self._evl_migrate_evidence_enabled(run_id):
                self._migrate_takeover_evidence_mailboxes(run_id, moved_holders)
            outgoing = {
                int(parent.holder_of(slot))
                for slot in range(int(act.owner_modulus))
                if act.holder_of(slot) != parent.holder_of(slot)
            } | {
                # B11: a RETIRE activation moves no holder, but the dead
                # block's composers must leave every expected set and the
                # heal/re-register path exactly like a superseded holder.
                int(parent.holder_of(slot))
                for block in (
                    act.retired_slot_set
                    - getattr(parent, "retired_slot_set", frozenset())
                )
                for slot in act.block_slots(int(block))
            }
            # R2: remember WHICH block each composer was retired from (the
            # lane fences exempt a cooperatively retired handoff holder).
            by_block = {}
            for block in range(int(act.owner_node_count())):
                moved = act.node_of(block) != parent.node_of(block)
                retired = block in act.retired_slot_set and block not in getattr(
                    parent, "retired_slot_set", frozenset()
                )
                if not (moved or retired):
                    continue
                for slot in act.block_slots(int(block)):
                    cid = int(parent.holder_of(slot))
                    if cid in outgoing:
                        by_block.setdefault(int(block), set()).add(cid)
            # A COOPERATIVELY DRAINED handoff holder is not a zombie: it drained
            # the block (``holder_drained:slot=B`` at the authority names the
            # outgoing node, at or below the block's new term), demotes itself on
            # this very activation and re-registers as a LEARNER (weight 0). Its
            # composers must stay registrable -- retiring them refused that
            # re-registration and the demotion killed the box (CPU soak
            # 2026-09-12). The lane fences still refuse its publications for the
            # block by writer term; only membership is kept.
            exempt = set()
            deferred = set()
            superseded = set()
            # Retirement UNITS (block, composers, parent_node, new_term, durable): the
            # current pass contributes one per moved/retired block; units whose
            # retirement was DEFERRED on an earlier pass (the drained-head lookup
            # FAILED) contribute the parent/term they had THEN, so a block that moved
            # again meanwhile is still judged against the handoff it drained from
            # (Review round 3 #6). Deferred units are DURABLE (store.retire_deferred,
            # Review round 4 #4): a relay restart re-evaluates them from the sweeper
            # (_retry_deferred_retirements) instead of forgetting the outgoing
            # composers forever -- the parent comparison after a restart sees only the
            # latest ACTIVE and its immediate parent.
            # units keyed by their identity (block, parent_node, new_term): a durable
            # unit for the CURRENT activation (deferred on an earlier pass of this very
            # comparison) merges into the current unit -- it is judged ONCE and its row
            # cleared on resolution; never evaluated twice with two verdicts
            units = {}
            for block, cids in sorted(by_block.items()):
                key = (int(block), int(parent.node_of(int(block))), max(int(act.term_of(s)) for s in act.block_slots(int(block))))
                units[key] = [set(cids), False]
            for entry in self._deferred_retirements(run_id):
                key = (int(entry["block"]), int(entry["parent_node"]), int(entry["new_term"]))
                cids = {int(c) for c in entry["cids"]}
                unit = units.setdefault(key, [set(), True])
                unit[0] |= cids
                unit[1] = True
            by_block = {}
            cooperative_units = []   # RC7: drained handoffs, persisted as ``cooperative`` verdicts (evidence only)
            head_cache = {}   # one authority lookup per block per pass (units of one block share it)
            for (block, parent_node, new_term), (cids, durable) in units.items():
                if int(block) not in head_cache:
                    head_cache[int(block)] = self._drained_handoff_head(run_id, int(block))
                head = head_cache[int(block)]
                if head == self.DRAINED_HEAD_UNKNOWN:
                    # cannot tell a drained handoff from a death right now: retire
                    # nothing for this unit on this pass (idempotent: the next mirror
                    # install or the sweeper re-evaluates), never a cooperative holder
                    # by accident; the unit is written durably BEFORE the pass ends
                    # (INSERT OR IGNORE: a standing row is never overwritten)
                    deferred |= cids
                    if not self._defer_retirement(run_id, int(block), cids, parent_node, new_term):
                        all_durable = False   # kept only in RAM: the mirror must not memoize this pass
                    continue
                if durable:
                    resolved.append((int(block), int(parent_node), int(new_term)))
                node = term = None
                if head:
                    try:
                        node = int(head.get("node", -1))
                        term = int(head.get("writer_term", -1))
                    except (TypeError, ValueError):
                        node = term = None
                # bound to THIS handoff's term window: the drain carries the block's
                # next term (old + 1); the coordinator's retirement activates at that term
                # and its adoption one above it -- an older drain (a timed-out handoff the
                # holder resumed from is tombstoned ``abandoned`` by the holder; a crashed
                # holder's stale head is out of the window once the block's term moved on)
                # never exempts a later genuine failure of the same holder (Review round 2 #6)
                if (node is not None and not head.get("abandoned") and node == parent_node
                        and new_term - 1 <= term <= new_term):
                    exempt |= cids
                    cooperative_units.append((int(block), set(cids), int(parent_node), int(new_term)))
                    continue
                if term is not None and term > new_term:
                    # a LATER handoff of the block wrote the head since -- a drain OR an
                    # abandoned tombstone, heads are term-monotonic either way, so this
                    # departure's own drain, if there was one, is gone: whether it was
                    # cooperative is UNKNOWABLE now -- never retired on a guess (Review
                    # round 2 #1 / round 3 #1: A -> B -> A re-judged A's first departure
                    # against B's later head and retired A); the lane fences refuse a
                    # dead old holder's publications by writer term regardless
                    superseded |= cids
                    continue
                by_block.setdefault(int(block), set()).update(cids)
            # what is retired on this pass is exactly what the units judged retirable
            # (a composer judged retirable by any unit is retired; deferred, exempt and
            # superseded composers are only those no unit retires) -- and NEVER a
            # composer that HOLDS a block in the ACTIVE record: a live owner is not a
            # zombie whatever an older unit says about its earlier departure
            live = {int(c) for c in act.holders}
            for block in list(by_block):
                by_block[block] -= live
                if not by_block[block]:
                    del by_block[block]
            outgoing = set().union(*by_block.values()) if by_block else set()
            kept_live = live & (set().union(*(u[0] for u in units.values())) if units else set()) - outgoing
            if kept_live and (kept_live & (deferred | exempt | superseded)) != kept_live:
                logger.warning(
                    "outgoing composers that hold a block in the ACTIVE record are never retired run=%s composers=%s",
                    run_id, sorted(kept_live - deferred - exempt - superseded),
                )
                self._record("members_retire_live_holder_skipped", float(len(kept_live - deferred - exempt - superseded)))
            deferred -= outgoing
            exempt -= outgoing
            superseded -= outgoing
            if superseded:
                logger.warning(
                    "outgoing holders of a departure a later drain superseded are not retired run=%s composers=%s",
                    run_id, sorted(superseded),
                )
                self._record("members_retire_superseded", float(len(superseded)))
            if deferred:
                logger.warning(
                    "outgoing holders NOT retired this pass (drained-head lookup failed) run=%s composers=%s",
                    run_id, sorted(deferred),
                )
                self._record("members_retire_deferred", float(len(deferred)))
            if exempt:
                logger.warning(
                    "outgoing holders of a drained handoff kept registrable run=%s composers=%s",
                    run_id, sorted(exempt),
                )
                self._record("members_handoff_exempt", float(len(exempt)))
        except Exception:
            logger.exception("outgoing-holder retirement failed for %s", run_id)
            return False
        from mesh.runtime.assignment_finality import retirement_reason

        # RC7: the COOPERATIVE verdict is persisted too (positive evidence for the join door's same-id
        # re-entry, ops/fleet/join_node.py --vacated-owner); it is not a retirement: Register, the
        # fences and load_retired_members ignore it. Best effort: a failed write only loses evidence,
        # which makes the join door fall back to a fresh identity (never the unsafe side).
        for block, cids, parent_node, new_term in cooperative_units:
            keep = set(cids) & exempt
            if not keep:
                continue
            try:
                self.store.retire_members(run_id, sorted(keep), retirement_reason(act.revision, block), time.time(),
                                          verdict="cooperative", node=parent_node, term=new_term)
            except Exception:  # noqa: BLE001 - evidence only
                logger.exception("cooperative verdict write failed for %s block %s", run_id, block)
        if not outgoing:
            self._holder_cache_invalidate(run_id)
            self._clear_deferred_retirements(run_id, resolved)   # exempt-only: nothing to make durable first
            return all_durable
        placed = set()
        # RC7: the verdict (non-cooperative: no drain head bound to THIS departure's term
        # window) is persisted with the row, bound to the departing node and the block's
        # new term; the lane fences read it and nothing else.
        judged = {}
        for (block, parent_node, new_term), (cids, _durable) in units.items():
            for cid in cids:
                judged.setdefault(int(cid), (int(parent_node), int(new_term)))
        for block, cids in sorted(by_block.items()):
            for (node, term), group in sorted(_group_by(cids, lambda c: judged.get(int(c), (-1, -1))).items()):
                self.store.retire_members(
                    run_id, sorted(group), retirement_reason(act.revision, block), time.time(),
                    verdict="noncooperative", node=node, term=term,
                )
            placed |= set(cids)
        if outgoing - placed:
            self.store.retire_members(
                run_id, outgoing - placed, f"promotion:{act.revision}", time.time(), verdict="noncooperative"
            )
        # the retirement rows are committed: the durable units they came from may go
        self._clear_deferred_retirements(run_id, resolved)
        self._holder_cache_invalidate(run_id)
        state = self._runs.get(run_id)
        if state is not None:
            with state.lock:
                self._retired_composers(state)
                fresh = outgoing - state.retired_composers
                state.retired_composers |= outgoing
                for cid in outgoing:
                    member = state.members.get(int(cid))
                    if member is not None:
                        member.retired = True
                        member.live = False
                if fresh:
                    state.membership_epoch += 1
        self._record("members_retired", float(len(outgoing)))

    # -------------------------------------------- fleet-assignment eviction --
    # Operator eviction/purge of ONE node's per-composer queues
    # (ops/fleet/fleet_assignment.py evict/purge; mesh/runtime/fleet_assignment
    # is the safety verdict). Two steps, both idempotent and both refused
    # for a composer that still holds a block in the ACTIVE record:
    #   evict_node_composers -> durable retire (zombie Register NACKed, out of
    #       expected sets and state fan-out) exactly like _retire_outgoing_holders;
    #   purge_node_queues   -> requires the retire; drops RAM + durable mailboxes
    #       addressed to the composers, their member rows, a lease the node
    #       holds and its trunk-home envelopes. Never a committed round,
    #       trunk record, EVL row, promotion head or escrow row.
    # Reachable in-process only (no RPC yet): the CLI executes the durable
    # half against the store on the relay host and prints these calls.
        return all_durable

    def _live_holder_composers(self, run_id: str) -> set:
        """Composers that hold a block in the ACTIVE (or a PENDING) record."""
        if self.store is None:
            return set()
        try:
            import json as _json

            from mesh.runtime.owner_assignment import OwnerAssignment

            active_json, pending_json = self.store.load_assignments(run_id)
            out: set = set()
            for payload in (active_json, pending_json):
                if payload:
                    rec = OwnerAssignment.from_json_dict(_json.loads(payload))
                    out |= {int(c) for c in rec.holders}
            return out
        except Exception:
            logger.exception("live holder lookup failed for %s", run_id)
            raise

    def evict_node_composers(
        self, run_id: str, *, node_id: int, composer_ids, reason: str,
        dry_run: bool = False,
    ) -> dict:
        """Durably retire a departed node's composers. Refuses a live holder."""
        cids = sorted({int(c) for c in composer_ids})
        if not cids:
            raise ValueError("evict_node_composers: no composer ids")
        live = self._live_holder_composers(run_id) & set(cids)
        if live:
            raise ValueError(
                f"evict_refused_live_holder: composers {sorted(live)} of node "
                f"{int(node_id)} hold a block in the ACTIVE/PENDING assignment; "
                "retire or hand off the block first"
            )
        plan = {"op": "retire_members", "run_id": run_id, "node_id": int(node_id),
                "composer_ids": cids, "reason": str(reason)}
        if dry_run:
            return dict(plan, dry_run=True)
        if self.store is not None:
            self.store.retire_members(run_id, cids, str(reason), time.time(), verdict="evicted", node=int(node_id))
        fresh = 0
        state = self._runs.get(run_id)
        if state is not None:
            with state.lock:
                self._retired_composers(state)
                fresh = len(set(cids) - state.retired_composers)
                state.retired_composers |= set(cids)
                for cid in cids:
                    member = state.members.get(int(cid))
                    if member is not None:
                        member.retired = True
                        member.live = False
                if fresh:
                    state.membership_epoch += 1
        self._record("members_evicted_operator", float(len(cids)))
        return dict(plan, retired=len(cids), fresh=fresh)

    def purge_node_queues(
        self, run_id: str, *, node_id: int, composer_ids, dry_run: bool = False,
    ) -> dict:
        """Discard every undeliverable queue entry of a RETIRED node. Refuses
        composers that were not retired first (evict_node_composers or a
        committed promotion) and any live holder. Returns per-queue counts."""
        cids = sorted({int(c) for c in composer_ids})
        if not cids:
            raise ValueError("purge_node_queues: no composer ids")
        live = self._live_holder_composers(run_id) & set(cids)
        if live:
            raise ValueError(
                f"purge_refused_live_holder: composers {sorted(live)} hold a block"
            )
        retired: set = set()
        if self.store is not None:
            retired = set(self.store.load_retired_members(run_id))
        state = self._runs.get(run_id)
        if state is not None:
            with state.lock:
                retired |= self._retired_composers(state)
        missing = sorted(set(cids) - retired)
        if missing:
            raise ValueError(
                f"purge_refused_not_retired: composers {missing} of node "
                f"{int(node_id)} are not retired; run evict first"
            )
        counts: dict = {"op": "purge_node_queues", "run_id": run_id, "node_id": int(node_id),
                        "composer_ids": cids, "ram_mailbox_items": 0, "ram_mailbox_bytes": 0,
                        "ram_members": 0, "mailbox_rows": 0, "members_rows": 0,
                        "leases_released": [], "trunk_envelopes": 0}
        if state is not None:
            with state.lock:
                for cid in cids:
                    box = state.mailboxes.get(int(cid))
                    if box is not None:
                        counts["ram_mailbox_items"] += len(box.items)
                        counts["ram_mailbox_bytes"] += int(box.nbytes)
                    if int(cid) in state.members:
                        counts["ram_members"] += 1
        if self.store is not None:
            durable = self.store.node_queue_counts(run_id, cids, int(node_id))
            counts["mailbox_rows"] = int(durable["mailbox_rows"])
            counts["members_rows"] = int(durable["members"])
            counts["leases_released"] = list(durable["leases_held"])
            counts["trunk_envelopes"] = int(durable["trunk_envelopes"])
        if dry_run:
            return dict(counts, dry_run=True)
        if state is not None:
            with state.lock:
                for cid in cids:
                    box = state.mailboxes.pop(int(cid), None)
                    if box is not None:
                        with box.arrival:
                            box.items.clear()
                            box.nbytes = 0
                            box.arrival.notify_all()
                    member = state.members.get(int(cid))
                    if member is not None:
                        member.retired = True
                        member.live = False
        if self.store is not None:
            counts["mailbox_rows"] = self.store.purge_composer_mailboxes(run_id, cids)
            counts["members_rows"] = self.store.delete_members(run_id, cids)
            counts["leases_released"] = self.store.release_lease_if_holder(run_id, int(node_id))
            counts["trunk_envelopes"] = self.store.trunk_env_drop_node(run_id, int(node_id))
        self._record("node_queues_purged", 1.0)
        logger.warning(
            "fleet_assignment purge run=%s node=%d composers=%s ram_items=%d "
            "mailbox_rows=%d members_rows=%d leases=%s trunk_envelopes=%d",
            run_id, int(node_id), cids, counts["ram_mailbox_items"],
            counts["mailbox_rows"], counts["members_rows"],
            counts["leases_released"], counts["trunk_envelopes"],
        )
        return counts

    def _touch_member(self, state: RunState, composer_id: int) -> None:
        """Refresh a member's liveness clock on ANY authenticated contact.

        The heal half of ejection aging (§2c): a member that was ejected
        for silence and then reappears (network blip healed, box slow but
        alive) is immediately live again — expected/known/fanout resume.
        Cheap enough for every RPC: one dict lookup + two field writes.
        """
        # Under state.lock (Review re-review P1#6a): the aging sweep reads
        # last_seen and writes live under the lock; an unlocked touch could
        # be overwritten by a concurrent eject that already passed its
        # check, leaving a freshly-alive member ejected until its NEXT
        # contact.
        with state.lock:
            member = state.members.get(int(composer_id))
            if member is None:
                return
            if getattr(member, "recovered", False):
                # Only Register re-admits a disk-recovered row.
                return
            if getattr(member, "retired", False):
                # A promotion-retired composer NEVER heals (B5): its
                # slots have a new writer; a zombie touching its clock
                # must not re-enter expected sets.
                return
            member.last_seen = time.monotonic()
            healed = not member.live
            if healed:
                member.live = True
        if healed:
            self._record("member_healed")
            logger.warning(
                "member composer=%d node=%d HEALED after ejection "
                "(contact resumed)",
                int(composer_id), int(member.node_id),
            )

    def _age_out_members(self, state: RunState) -> None:
        """Eject members silent past MESH_BACKBONE_MEMBER_EJECT_S (§2c).

        Runs under the sweeper. Ejection flips live=False only: the row
        stays for mailbox routing exactly like a recovered member, so a
        heal is one flag write and nothing structural churns. A vanished
        ephemeral learner thereby drops out of expected_nodes, known
        completion, live-wait grace, and state fanout instead of pinning
        rounds and mailbox bytes until generation end."""
        horizon = _member_eject_s()
        if horizon <= 0:
            return
        now = time.monotonic()
        with state.lock:
            for member in state.members.values():
                if not member.live:
                    continue
                silent = now - float(member.last_seen)
                if silent >= horizon:
                    member.live = False
                    self._record("member_ejected")
                    logger.warning(
                        "member composer=%d node=%d weight=%.1f EJECTED: "
                        "silent %.0fs (>= %.0fs); heals on next contact",
                        int(member.composer_id), int(member.node_id),
                        float(member.weight), silent, horizon,
                    )

    def _peer_stub(self, endpoint: str, *, grpc_only: bool = False, lane: str = ""):
        """Peer stub: the fabric bus when attached, else a cached gRPC
        channel. ``grpc_only`` forces the direct channel -- the EVL
        replication lane (SyncExperts/FetchBlob/RelayDeliver over the VPC
        --peer endpoints) is not a fabric surface. ``lane`` names a
        dedicated channel (own TCP connection) for that lane: EVL forward
        legs (lane "evl") must not queue behind trunk forward_submit bulk
        envelopes, which filled the shared channel's send queue with
        hundreds of MB in bursts (b134 relay_a)."""
        bus = getattr(self, "fabric_bus", None)
        transport = self._transport_endpoint(endpoint)
        if bus is not None and not grpc_only:
            from mesh.runtime.fabric.stub import FabricStub, resolve_fabric_peer

            peers = getattr(self, "fabric_peers", {}) or {}
            dest = (
                peers.get(transport)
                or peers.get(endpoint)
                or resolve_fabric_peer(transport)
                or resolve_fabric_peer(endpoint)
                or transport
            )
            return FabricStub(bus, dest_peer=str(dest))
        endpoint = transport
        options = [
            ("grpc.max_send_message_length", _MAX_MESSAGE),
            ("grpc.max_receive_message_length", _MAX_MESSAGE),
            ("grpc.keepalive_time_ms", 20000),
            ("grpc.keepalive_permit_without_calls", 1),
        ]
        with self._peer_lock:
            if lane:
                channel = self._peer_lane_channels.get((endpoint, lane))
                if channel is None:
                    # A local subchannel pool + a lane arg: never share the
                    # default channel's connection through gRPC's global pool.
                    from .tls import make_grpc_channel
                    channel = make_grpc_channel(
                        endpoint,
                        options=options + [
                            ("grpc.use_local_subchannel_pool", 1),
                            ("mesh.channel_lane", str(lane)),
                        ],
                    )
                    self._peer_lane_channels[(endpoint, lane)] = channel
                return pb_grpc.BackboneStub(self._relay_signed_channel(channel, (endpoint, lane)))
            channel = self._peer_channels.get(endpoint)
            if channel is None:
                from .tls import make_grpc_channel
                channel = make_grpc_channel(endpoint, options=options)
                self._peer_channels[endpoint] = channel
            return pb_grpc.BackboneStub(self._relay_signed_channel(channel, (endpoint, "")))

    # ------------------------------------- relay-to-relay caller authentication --
    def _relay_caller_runtime(self):
        """The relay runtime when the run seals a relay policy, else None.

        Relay-to-relay caller authentication is selected ONLY by the sealed
        ``relay_tier_policy``; without it nothing is signed or checked."""
        disp = getattr(self, "dyn_dispatcher", None)
        ctx = getattr(disp, "context", None) if disp is not None else None
        rt = getattr(ctx, "relay_runtime", None) if ctx is not None else None
        if rt is None:
            return None
        from . import relay_caller_auth as _rca

        return rt if _rca.enforced(getattr(rt, "ro", None)) else None

    def _relay_caller_signer(self):
        rt = self._relay_caller_runtime()
        if rt is None:
            return None
        seed = getattr(getattr(rt, "node", None), "seed", None)
        if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
            return None
        return bytes(seed), str(rt.ro.get("run_id", ""))

    def _relay_peer_audience(self, key, channel):
        """Peer id of the relay behind a peer channel: asked once with Ping,
        accepted only when it is in the current signed relay set."""
        rt = self._relay_caller_runtime()
        if rt is None:
            return None
        from . import relay_caller_auth as _rca

        cache = getattr(self, "_peer_audience_cache", None)
        if cache is None:
            cache = self._peer_audience_cache = {}
        now = time.monotonic()
        hit = cache.get(key)
        if hit is not None and hit[0] is channel and now - hit[2] < 60.0:
            return hit[1]
        try:
            _resp, call = pb_grpc.BackboneStub(channel).Ping.with_call(pb.PingRequest(), timeout=5.0)
            peer = None
            for k, v in call.initial_metadata() or ():
                if str(k).lower() == _rca.PEER_ID_METADATA_KEY:
                    peer = bytes(v) if isinstance(v, (bytes, bytearray)) else None
            keys = rt._active_learner_tier_relays() or {}
        except Exception:  # noqa: BLE001
            self._record("relay_caller_audience_unknown")
            return None
        if peer is None or peer not in keys:
            self._record("relay_caller_audience_unknown")
            return None
        cache[key] = (channel, peer, now)
        return peer

    def _relay_signed_channel(self, channel, key):
        if self._relay_caller_runtime() is None:
            return channel
        from . import relay_caller_auth as _rca

        cache = getattr(self, "_peer_signed_channels", None)
        if cache is None:
            cache = self._peer_signed_channels = {}
        hit = cache.get(key)
        if hit is None or hit[0] is not channel:
            interceptor = _rca.RelayCallerClientInterceptor(
                signer=self._relay_caller_signer,
                audience=lambda: self._relay_peer_audience(key, channel),
            )
            hit = (channel, grpc.intercept_channel(channel, interceptor))
            cache[key] = hit
        return hit[1]

    def _verify_relay_caller(self, context, method: str, message):
        """(enforced, caller_peer_id, error). Not enforced -> (False, None, "").
        Enforced and proven -> (True, peer_id, ""). Enforced and not proven ->
        (True, None, reason): the handler must not treat the caller as a relay."""
        rt = self._relay_caller_runtime()
        if rt is None:
            return False, None, ""
        from . import relay_caller_auth as _rca

        # A relay's statement is single use (its nonce is noted when it verifies). One call may ask
        # twice whether its caller is a relay (the upload precheck, then the replica mode of the same
        # call): the second question gets the first answer instead of finding the nonce used.
        _memo_tls = self.__dict__.get("_relay_caller_memo")
        if _memo_tls is None:
            _memo_tls = self.__dict__.setdefault("_relay_caller_memo", threading.local())
        _memo = getattr(_memo_tls, "last", None)
        if (_memo is not None and context is not None and _memo[0] is context and _memo[1] == str(method)
                and _memo[3] is message):
            return _memo[2]         # the same call asked about the same message (a statement covers ONE)

        def _answer(result):
            _memo_tls.last = (context, str(method), result, message)
            return result

        hit = getattr(self, "_relay_caller_verifier_cache", None)
        if hit is None or hit[0] is not rt:
            hit = self._relay_caller_verifier_cache = (rt, _rca.verifier_for_runtime(rt))
        verifier = hit[1]
        if verifier is None:
            self._record("relay_caller_auth_rejected")
            return True, None, "relay caller verifier unavailable"
        try:
            caller = verifier.verify(
                _rca.metadata_value(context, _rca.METADATA_KEY),
                method=method, digest=_rca.request_digest(message),
            )
        except _rca.RelayCallerAuthError as exc:
            self._record("relay_caller_auth_rejected")
            self._record(f"relay_caller_auth_rejected:{method}")
            return _answer((True, None, str(exc)))
        self._record("relay_caller_auth_ok")
        self._record(f"relay_caller_auth_ok:{method}")
        return _answer((True, caller, ""))

    def _trunk_private_read_refusal(self, context, *, rpc: str, run_id: str, request, detail) -> str:
        """Trunk-home reads that only the home syncer and peer relays make
        (syncer state, learners' raw offer packets, reconcile state). Under a
        sealed relay policy with signed trunk auth required the caller must
        be a proven relay or carry the registered home's signature for this
        exact read. Returns "" when the caller may read, else the reason.
        Without a sealed relay policy the reads stay as they were (a mirror
        has no credential to present there)."""
        if self._relay_caller_runtime() is None:
            return ""
        from . import relay_caller_auth as _rca
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError, home_auth_claimed_holder

        relay_err = ""
        if _rca.metadata_value(context, _rca.METADATA_KEY):
            _enforced, caller, relay_err = self._verify_relay_caller(context, rpc, request)
            if caller is not None:
                return ""
        verifier = self._trunk_auth()
        if not getattr(verifier, "require_auth", False):
            return ""
        try:
            verifier.verify_home_rpc(
                context, rpc=rpc, run_id=run_id, holder_id=home_auth_claimed_holder(context), detail=detail,
            )
        except TrunkAuthError as exc:
            _said_hooks.who_peer(context, rpc)
            self._record("trunk_private_read_refused")
            return f"auth_rejected:{exc}" + (f" (relay_caller_auth:{relay_err})" if relay_err else "")
        return ""

    def _trunk_content_binding_required(self) -> bool:
        """Under a sealed relay policy with signed trunk auth a put must also
        carry the home's signature over the content ids of its bytes."""
        return self._relay_caller_runtime() is not None and bool(
            getattr(self._trunk_auth(), "require_auth", False)
        )

    def _trunk_checkpoint_statement_sent(self, context) -> bool:
        """Whether a checkpoint put must be checked against the home's signed
        content statement: always where the binding is required, and
        whenever the caller sent one. A statement that is sent is verified
        like any home header and then kept with the stored row, so the home
        that later reads the checkpoint back can verify who wrote it."""
        if self._trunk_content_binding_required():
            return True
        from mesh.runtime.backbone.trunk_auth import HOME_CONTENT_AUTH_HEADER

        return bool(self._context_meta_map(context).get(HOME_CONTENT_AUTH_HEADER))

    def _refuse_unauthenticated_lane(self, context, lane: str) -> None:
        """Lanes with no caller authentication at all (the canonical-root
        chain lane; the static promotion executor's escrow) are closed on a
        relay whose run is open to the public (a relay policy OR open
        admission sealed): no such lane has a caller a relay could verify."""
        if self._relay_caller_runtime() is not None or self._public_run_sealed():
            _said_hooks.who_peer(context, lane)
            self._record("unauthenticated_lane_refused")
            self._record(f"unauthenticated_lane_refused:{lane}")
            context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                f"lane_closed:{lane} has no caller authentication and is closed on a relay of a public run",
            )

    def _refuse_unsigned_trunk_lane(self, context, lane: str) -> None:
        """The canonical-root chain uploads (TrunkOffer, TrunkPutBlob) carry no caller
        authentication and read their whole body before anything is decided.  On a relay whose
        trunk verifier requires signatures (a run that signs its trunk uses the trunk home, not
        this lane) they are closed, whether or not a relay policy is sealed."""
        if bool(getattr(self._trunk_auth(), "require_auth", False)):
            _said_hooks.who_peer(context, lane)
            self._record("unauthenticated_lane_refused")
            context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                f"lane_closed:{lane} has no caller authentication and is closed where trunk signatures are required",
            )

    def _require_relay_caller(self, context, method: str, message) -> None:
        """Abort PERMISSION_DENIED unless the caller proved it is a relay in
        the current signed relay set. A no-op without a sealed relay policy."""
        enforced, caller, err = self._verify_relay_caller(context, method, message)
        if enforced and caller is None:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, f"relay_caller_auth:{err}")

    def _trunk_peer_mode_refusal(self, context, *, rpc: str, home, run_id: str, message) -> str:
        """A caller asked for the relay peer mode of a trunk RPC (header
        ``x-mesh-trunk-env-replica`` or ``x-mesh-trunk-peer-sync``). The header
        is only the request: the mode is granted when dynamic homes is sealed
        AND the caller proved, with the signed per-call relay statement, that
        it is a relay in the current signed relay set (so the run must seal a
        relay policy). Returns "" when granted, else the refusal reason; the
        handler refuses the call, it never falls back to trusting the header."""
        if not self._dynamic_homes_sealed_enabled(home, run_id):
            return "auth_rejected:peer_mode_disabled"
        _enforced, caller, err = self._verify_relay_caller(context, rpc, message)
        if caller is None:
            return "auth_rejected:relay_caller_auth:" + (err or "no sealed relay policy")
        return ""

    def _poison_csrda_round(self, run_id: str, round_key: str, reason: str) -> None:
        """Durable typed-fatal terminal row (§5.8): served by FetchResult with
        dtype 'poison'; fences answer committed=True and the fetch then
        surfaces the poison — a tombstone must never erase this diagnosis."""
        self._record("csrda_rounds_poisoned")
        logger.error("csrda round %s POISONED: %s", round_key, reason)
        if self.store is None:
            return
        try:
            self.store.put_round(
                run_id=run_id, round_key=round_key, dtype="poison",
                payload=reason.encode()[:512], weight=0.0, contributors=0,
                committed_at=time.time(),
            )
        except Exception:  # noqa: BLE001
            logger.exception("could not persist poison row for %s", round_key)
            return
        tap = getattr(self.store, "journal_tap", None)
        if tap is not None:
            # A0 tap (review A0 #5a): poison event, after the durable
            # state change. Notify-only, never raises.
            tap.notify_round_terminal(
                run_id, round_key, "poison", reason=reason
            )

    def _csrda_expected_boxes(self, state: RunState) -> set[int]:
        """Node/box ids whose offers COUNT (owners): weight>0 live members.

        Opportunistic learners (weight-0 members) merge when present but
        must never satisfy quorum, arbitrate ref cohorts, or anchor
        retention (Review final-round #4-#7): two ahead learners could
        otherwise deadline-commit a trunk round before any owner arrived.
        """
        with state.lock:
            return {
                int(m.node_id)
                for m in state.members.values()
                if m.weight > 0.0
                and getattr(m, "live", True)
                and not getattr(m, "retired", False)
            }

    def _csrda_quorum(self, state: RunState) -> int:
        quorum = max(1, int(self.config.csrda_quorum))
        with state.lock:
            declared = int(state.node_count)
        if declared > 0:
            quorum = min(quorum, declared)
        return quorum

    def _csrda_rate_limited(self, header) -> str | None:
        """Per-origin admission valve (WSC_CSRDA_MERGE.md §12).

        ATOMIC check-and-stamp (a check-then-stamp-later split admitted
        every concurrent request that observed limit-1 stamps — Review r2
        #3b). Quota is ATTEMPT-based: the Contribute triage consults this
        for every csrda request that would reach the DECODE — round
        creation and folds into existing live rounds alike (Review r4 #1:
        the decode is the amplifier being metered; rejected attempts never
        join contributor sets and could otherwise repeat forever). Only
        proven-duplicate retries and terminal keys, answered pre-decode,
        skip it. Refusals ride the retryable `csrda_backpressure` NACK
        class: the round drops, the delta stays in local EF and re-offers.
        """
        limit = int(self.config.csrda_max_contribs_per_min)
        if limit <= 0:
            return None
        key = (header.run_id, int(header.node_id))
        now = time.monotonic()
        with self._csrda_admission_lock:
            stamps = self._csrda_admission.setdefault(key, deque())
            while stamps and now - stamps[0] > 60.0:
                stamps.popleft()
            if len(stamps) >= limit:
                self._record("csrda_rate_limited")
                return (
                    f"csrda_backpressure: origin node {header.node_id} "
                    f"exceeded {limit} contributions/min"
                )
            stamps.append(now)
        return None

    def _prune_csrda_admission(self) -> None:
        """Sweeper hygiene: drop origins whose whole window expired, so
        retired runs and one-shot identities never accumulate for process
        lifetime."""
        now = time.monotonic()
        with self._csrda_admission_lock:
            for key in list(self._csrda_admission):
                stamps = self._csrda_admission[key]
                while stamps and now - stamps[0] > 60.0:
                    stamps.popleft()
                if not stamps:
                    del self._csrda_admission[key]

    def _csrda_result_dtype_code(self) -> int:
        name = (self.config.csrda_result_dtype or "f32").strip().lower()
        table = {
            "f32": csrda_wire.RESULT_F32,
            "f16": csrda_wire.RESULT_F16,
            "int8": csrda_wire.RESULT_INT8,
            # The canonical production encoding (WSC_CSRDA_MERGE.md §12):
            # the validated uplink quantizer applied to the merged sums, so
            # both directions of the lane speak the recipe's codec.
            "hq4": csrda_wire.RESULT_HQ4,
        }
        if name not in table:
            raise MergeError(f"unknown csrda result dtype {name!r}")
        return table[name]

    def _purge_csrda_load_cache_locked(self) -> None:
        """Drop expired durable-load share entries. Caller holds
        `_csrda_pull_lock`. Entries are inserted in monotonic-time order
        (invalidation pops before any re-insert), so expiry is always a
        front-of-dict sweep -- without it, up to `_CSRDA_LOAD_CACHE_MAX`
        payload blobs would stay referenced long after their 5 s window."""
        now = time.monotonic()
        while self._csrda_load_cache:
            _key, (stamp, _row) = next(iter(self._csrda_load_cache.items()))
            if now - stamp < _CSRDA_LOAD_CACHE_TTL_S:
                break
            self._csrda_load_cache.popitem(last=False)

    def committer_for(self, round_key: str) -> str:
        """A6-01. Relay ids, when configured, are the election domain.
        Otherwise the sorted public endpoint set (today's static path)."""
        identities = getattr(self, "_relay_identities", None)
        if identities:
            ordered = tuple(sorted(identities))
            return ordered[stable_index(round_key, len(ordered))]
        return self.backbones[stable_index(round_key, len(self.backbones))]

    @staticmethod
    def _dest_split_home() -> bool:
        """Dest-split plane home: this process owns every round that lands
        here. The 3-home digest set still lists --peer (topology §3.3),
        but hashing a committer across those peers made relay_c/relay_d
        forward CSRDA fences and tree-plane FetchResult to a home that
        never saw the contribute (ae32: fence UNKNOWN + 300s router
        timeouts). SINGLE_HOME is the existing alias.
        """
        for name in (
            "MESH_BACKBONE_PLANE_HOME",
            "MESH_BACKBONE_CSRDA_SINGLE_HOME",
        ):
            raw = os.environ.get(name)
            if raw is not None and str(raw).strip().lower() in {
                "1", "true", "yes", "on",
            }:
                return True
        return False

    def _plane_home_mailbox(self) -> bool:
        """Whether mailbox items that land here must stay here.

        gRPC-era routing stored an item on the dest composer's region
        backbone because the consumer Polled that region. Fabric
        dest-split reversed the consumer: Poll goes to CHANNEL_PEERS
        owner/ckpt/ctl, not member.region. Relaying on member.region
        then ACKs into a mailbox nobody Polls.

        ``MESH_BACKBONE_PLANE_HOME`` is the env form. ``fabric_bus`` is
        the structural form — set on every fabric.syncer even when the
        env flag is lost on respawn (the ae47 class).
        """
        return self._dest_split_home() or getattr(self, "fabric_bus", None) is not None

    def _owner_mailbox_homes(self) -> MailboxHomes:
        """Owner-region mailbox homes (mailbox_homes.py): the same
        MESH_BACKBONE_OWNER_REGION_MAP the trainers seal, read once. Empty
        (the legacy launch) = every mailbox item that lands here stays
        here, byte-identical to the plane-home behaviour."""
        homes = getattr(self, "_owner_mailbox_homes_cache", None)
        if homes is None:
            try:
                homes = MailboxHomes.from_env(strict=False)
            except ValueError:
                logger.exception(
                    "MESH_BACKBONE_OWNER_REGION_MAP unparseable on the relay; "
                    "mailbox items stay where they land"
                )
                homes = MailboxHomes({})
            self._owner_mailbox_homes_cache = homes
        return homes

    _MEMBER_UNSET = object()

    def _mailbox_home_region(self, state, dest: int, *, member=_MEMBER_UNSET) -> str | None:
        """Region that homes ``dest``'s mailbox under the owner map, or
        None (unmapped composer / no map / nothing to fence on).

        Resolution order (planehome review D3/D5): coordination ids
        (supervisors, 900000+node) never route; the membership row's
        node id when this relay knows the composer (Register is mirrored
        to every peer; ``member`` is the row the caller already fetched
        under state.lock, D4 -- the lock is only re-taken when the caller
        passes nothing); else the SEALED layout
        (MESH_OWNER_NODE_COMPOSER_MAP on the relay). Never an identity
        ``cid // span`` guess: fencing on a guess would refuse correctly
        routed evidence for any roster whose positions differ from node
        ids during a membership gap."""
        homes = self._owner_mailbox_homes()
        if not homes:
            return None
        dest = int(dest)
        if dest >= _COORDINATION_CID_BASE:
            return None
        if member is self._MEMBER_UNSET:
            with state.lock:
                member = state.members.get(dest)
        if member is not None:
            return homes.region_of(dest, node_id=int(member.node_id))
        if not homes.layout:
            return None
        return homes.region_of(dest)

    def _is_committer(self, round_key: str) -> bool:
        if self._dest_split_home():
            return True
        identities = getattr(self, "_relay_identities", None)
        if identities:
            self_id = getattr(self, "_relay_self_id", None)
            if not self_id:
                # [DECISION] RuntimeError, same class as the VPC dial refusal.
                # gRPC handlers do not catch DynError. Startup already
                # SystemExits when this relay has no id in a configured set.
                raise RuntimeError(
                    "relay identities are configured but this relay has no relay id"
                )
            return self.committer_for(round_key) == self_id
        return self.committer_for(round_key) == self.backbone_self

    def _get_oa_log_reader(self, store, ro, *, part, hwm_path, head_provider):
        """Return a cached incremental OpenAdmissionStoreReader (O(1) hot path on unchanged log head)."""
        from mesh.control import open_admission as _OA

        cache_key = (
            id(store),
            str(ro.get("run_id", "")),
            str(hwm_path) if hwm_path is not None else None,
            id(head_provider) if head_provider is not None else None,
        )
        lock = getattr(self, "_oa_log_reader_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._oa_log_reader_lock = lock
        with lock:
            cached = getattr(self, "_oa_log_reader_cache", None)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            reader = _OA.OpenAdmissionStoreReader(
                store, ro, partition=part, hwm_path=hwm_path, head_log_head_provider=head_provider,
            )
            self._oa_log_reader_cache = (cache_key, reader)
            return reader

    def _verify_open_admission_log_anchor(self, run_id: str) -> tuple[bool, str]:
        """Verify open-admission log integrity, persistent HWM, and signed-head anchor for ``run_id`` (H3)."""
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        ro = getattr(dyn_rt, "ro", None) if dyn_rt is not None else None
        if not isinstance(ro, dict) or ro.get("run_id") != run_id:
            return True, ""
        from mesh.control import open_admission as _OA, schema as _S
        if not _OA.is_enabled(ro):
            return True, ""
        store = getattr(dyn_rt, "store", None)
        if store is None:
            return False, "open_admission_store_unavailable"
        part = getattr(dyn_rt, "members_partition", None) or _S.Partition(str(ro["run_id"]), "members")
        hwm_path = getattr(dyn_rt, "open_admission_hwm_path", None)
        head_provider = getattr(dyn_rt, "signed_head_open_admit_log_head", None)
        if not callable(head_provider):
            head_provider = None
        reader = self._get_oa_log_reader(
            store, ro, part=part, hwm_path=hwm_path, head_provider=head_provider,
        )
        try:
            reader.verify_log_integrity()
            return True, ""
        except Exception as exc:  # noqa: BLE001
            return False, f"open_admission_log_refused:{exc}"

    @staticmethod
    def _leased_tier_composers_from_store(store, ro, part, reader, lh_doc, log_state):
        """Composer ids leased to live, admitted learner-tier sessions, read from the control store (the
        real-hardware lane's check, 1e1fd61d1); an error text when the store cannot be read."""
        from mesh.control import learner_tier as _LT, open_admission as _OA

        out: set[int] = set()
        adm_store = _LT.LearnerAdmissionStore(store, ro, partition=part)
        try:
            sess_rows, sess_rev = _OA.store_prefix(store, adm_store.session_prefix())
        except Exception as exc:  # noqa: BLE001
            return f"open_admission_store_error: {exc}"
        revoked_in_log = {
            rpid: int(st.get("revoke_min_incarnation", 1))
            for rpid, st in (log_state or {}).items()
            if bytes(st.get("revoke_digest") or _OA.ZERO_DIGEST) != _OA.ZERO_DIGEST
        }
        for srow in sess_rows:
            try:
                ptr = adm_store._decode_session_pointer(srow.value)
            except Exception:  # noqa: BLE001
                continue
            pid = str(ptr["participant_id"])
            live_inc = int(ptr.get("incarnation", 0))
            if live_inc < 1 or "composer_base" not in ptr:
                continue
            if adm_store.is_departed(pid, live_inc):
                continue
            fenced_row, _ = store.get(adm_store.fence_key(pid, live_inc))
            if fenced_row is not None:
                continue
            if log_state is not None:
                rev_min = revoked_in_log.get(pid)
                if rev_min is not None and live_inc >= rev_min:
                    continue
                st = log_state.get(pid)
                if lh_doc is not None and (st is None or bytes(st.get("admit_digest") or _OA.ZERO_DIGEST) == _OA.ZERO_DIGEST):
                    continue
            else:
                if reader.is_revoked(pid, live_inc, revision=sess_rev):
                    continue
                if not reader.is_admitted(pid, live_inc, revision=sess_rev):
                    continue
            c_base = int(ptr["composer_base"])
            for cid in range(c_base, c_base + max(1, int(ptr.get("composer_count", 1)))):
                out.add(cid)
        return out

    def _register_caller_refusal(self, request, context) -> str:
        """'' when the caller of Register proved it owns the composer id (or the
        run does not seal open admission: base behaviour untouched), else the refusal.

        The caller's statement (mailbox_auth.sign_register_auth) is signed by
        the key that owns the composer id and covers the whole request.  A
        learner: its relay-vouched session proof verifies for the signing key
        and the id is the id derived from that key or inside its leased range.
        A member of the existing tier: the admitted member row whose composer
        range holds the id carries the signing key.  No read of the control
        store is made for a caller that carries no valid signature.
        """
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        ro = getattr(dyn_rt, "ro", None) if dyn_rt is not None else None
        if not isinstance(ro, dict) or ro.get("run_id") != request.run_id:
            return ""
        from mesh.control import open_admission as _OA
        if not _OA.is_enabled(ro):
            return ""
        from mesh.runtime.backbone import mailbox_auth as _MA

        auth = None
        try:
            for k, v in (context.invocation_metadata() if context is not None else ()) or ():
                if str(k).lower() == _MA.REGISTER_AUTH_METADATA_KEY and v:
                    auth = bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("latin-1")
                    break
        except Exception:  # noqa: BLE001
            auth = None
        cid = int(request.composer_id)
        try:
            parsed = _MA.verify_register_auth(
                auth, run_id=str(request.run_id), composer_id=cid, node_id=int(request.node_id),
                regions=((str(request.region or ""), "") if request.relayed else (str(request.region or ""),)),
                world_size=int(request.world_size or 0),
            )
            signer = bytes(parsed["node_pubkey"])
            if parsed["learner_proof"]:
                guard = self._evidence_guard()
                if guard is None:
                    raise _MA.MailboxAuthError("not_composer_owner", "no learner verifier on this relay")
                try:
                    verified = guard.verify_evidence(
                        participant_id=str(parsed["participant_id"]),
                        incarnation=int(parsed["incarnation"]),
                        learner_proof=parsed["learner_proof"],
                    )
                except Exception as exc:  # noqa: BLE001
                    raise _MA.MailboxAuthError("invalid_session", str(exc)[:160]) from None
                v_pub = (
                    verified.get("node_pubkey") if isinstance(verified, dict)
                    else getattr(verified, "node_pubkey", None)
                )
                if not isinstance(v_pub, (bytes, bytearray)) or bytes(v_pub) != signer:
                    raise _MA.MailboxAuthError("not_composer_owner", "session belongs to another key")
                if not guard.signer_may_name(verified, cid):
                    raise _MA.MailboxAuthError("not_composer_owner", "composer id is not this learner's")
            else:
                member_key = self._mailbox_member_pubkey(str(request.run_id), cid)
                if member_key is None or bytes(member_key) != signer:
                    raise _MA.MailboxAuthError(
                        "not_composer_owner", "no admitted member with this key holds the composer id")
        except _MA.MailboxAuthError as exc:
            _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
            self._record(f"register_refused_{exc.reason}")
            return f"register_refused:{exc}"
        return ""

    def _verify_open_admission_register(
        self,
        run_id: str,
        composer_id: int,
        claimed_world_size: int,
    ) -> tuple[bool, int | None, str]:
        """Enforce open-admission verification and world_size bounds on expert Register (M6).

        Returns ``(ok, admitted_bound, error_message)``. When open admission is not sealed on
        this relay's RunObject for ``run_id``, returns ``(True, None, "")`` so base behavior is
        untouched.
        """
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        ro = getattr(dyn_rt, "ro", None) if dyn_rt is not None else None
        if not isinstance(ro, dict) or ro.get("run_id") != run_id:
            return True, None, ""
        from mesh.control import learner_tier as _LT, members as _M, open_admission as _OA, schema as _S
        if not _OA.is_enabled(ro):
            return True, None, ""
        store = getattr(dyn_rt, "store", None)
        if store is None:
            return False, None, "open_admission_store_unavailable"
        part = getattr(dyn_rt, "members_partition", None) or _S.Partition(str(ro["run_id"]), "members")
        hwm_path = getattr(dyn_rt, "open_admission_hwm_path", None)
        head_provider = getattr(dyn_rt, "signed_head_open_admit_log_head", None)
        if not callable(head_provider):
            head_provider = None
        reader = self._get_oa_log_reader(
            store, ro, part=part, hwm_path=hwm_path, head_provider=head_provider,
        )
        try:
            lh_doc, log_state = reader.verify_log_integrity()
        except Exception as exc:  # noqa: BLE001
            return False, None, f"open_admission_log_refused: {exc}"
        max_nodes = _OA.effective_max_nodes(ro)
        log_seq = -1 if lh_doc is None else int(lh_doc["seq"])
        now_m = time.monotonic()
        learner_verifier = getattr(dyn_rt, "learner_verifier", None)
        has_tier2 = bool(
            learner_verifier is not None
            and getattr(learner_verifier, "_cache", None) is not None
            and getattr(learner_verifier, "_cache_started", False)
        )
        cache = getattr(self, "_oa_register_cache", None)
        if (
            cache is not None
            and cache[0] == run_id
            and cache[1] == log_seq
            and (now_m - cache[2]) < 2.0
            # an id that is not in the table re-reads the store at most twice a second,
            # whoever asks and however often
            and (has_tier2 or int(composer_id) in cache[3] or (now_m - cache[2]) < 0.5)
        ):
            admitted_composers, admitted_count = cache[3], cache[4]
        else:
            try:
                rows, rev = _OA.store_prefix(store, part.key("part/"))
            except Exception as exc:  # noqa: BLE001
                return False, None, f"open_admission_store_error: {exc}"
            admitted_composers = set()
            admitted_count = 0
            revoked_in_log = {
                rpid: int(st.get("revoke_min_incarnation", 1))
                for rpid, st in (log_state or {}).items()
                if bytes(st.get("revoke_digest") or _OA.ZERO_DIGEST) != _OA.ZERO_DIGEST
            }
            for row in rows:
                try:
                    pdoc = _M.PARTICIPANT_RECORD.decode(row.value)
                except Exception:  # noqa: BLE001
                    continue
                if pdoc.get("status") != "live":
                    continue
                live_inc = int(pdoc.get("incarnation", 0))
                pub = pdoc.get("node_pubkey")
                if live_inc < 1 or not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
                    continue
                pid = str(pdoc["participant_id"])
                if log_state is not None:
                    rev_min = revoked_in_log.get(pid)
                    if rev_min is not None and live_inc >= rev_min:
                        continue
                    st = log_state.get(pid)
                    if lh_doc is not None and (st is None or bytes(st.get("admit_digest") or _OA.ZERO_DIGEST) == _OA.ZERO_DIGEST):
                        continue
                else:
                    if reader.is_revoked(pid, live_inc, revision=rev):
                        continue
                    if not reader.is_admitted(pid, live_inc, node_pubkey=bytes(pub), revision=rev):
                        continue
                admitted_count += 1
                c_base = int(pdoc.get("composer_base", 0))
                c_cnt = max(1, int(pdoc.get("composer_count", 1)))
                for cid in range(c_base, c_base + c_cnt):
                    admitted_composers.add(cid)
            self._oa_register_cache = (run_id, log_seq, now_m, admitted_composers, admitted_count)
        if int(composer_id) not in admitted_composers:
            # Also check live Tier-2 learner_tier sessions (when sealed on RunObject),
            # where learners register with composer_id = node_id_for_pubkey(pubkey)
            # instead of holding a Tier-1 Members part/ row. Still fail-closed against
            # revocations, fences, departures, missing admission records, and max_nodes.
            learner_verifier = getattr(dyn_rt, "learner_verifier", None)
            cache = getattr(learner_verifier, "_cache", None) if learner_verifier is not None else None
            if cache is not None and getattr(learner_verifier, "_cache_started", False):
                target_cid = int(composer_id)
                matched_pid: str | None = None
                matched_inc: int = 0
                live_tier2_count = 0
                matched_leased = False     # the id is one a live session was LEASED (a real learner's composer id)
                highest_leased = -1
                for _attempt in range(2):
                    c_lock = getattr(cache, "_lock", None)
                    if c_lock is not None:
                        c_lock.acquire()
                    try:
                        sessions_snap = list(getattr(cache, "_sessions", {}).items())
                        revoked_snap = dict(getattr(cache, "_revoked", {}))
                        fenced_snap = set(getattr(cache, "_fenced", ()))
                        departed_snap = set(getattr(cache, "_departed", {}).keys())
                    finally:
                        if c_lock is not None:
                            c_lock.release()
                    live_tier2_count = 0
                    matched_pid = None
                    matched_inc = 0
                    matched_leased = False
                    highest_leased = -1
                    for spid, sptr in sessions_snap:
                        if not isinstance(sptr, dict):
                            continue
                        sinc = int(sptr.get("incarnation", 0) or 0)
                        if sinc < 1:
                            continue
                        if (spid, sinc) in fenced_snap or (spid, sinc) in departed_snap:
                            continue
                        min_rev = revoked_snap.get(spid)
                        if min_rev is not None and sinc >= int(min_rev):
                            continue
                        live_tier2_count += 1
                        if "composer_base" in sptr and int(sptr.get("composer_base", 0)) >= int(_LT.TIER_COMPOSER_BASE_START):
                            highest_leased = max(
                                highest_leased,
                                int(sptr["composer_base"]) + max(1, int(sptr.get("composer_count", 1))) - 1,
                            )
                        if matched_pid is None:
                            derived_cid = (
                                int.from_bytes(
                                    hashlib.blake2b(str(spid).encode("utf-8"), digest_size=4).digest(),
                                    "big",
                                )
                                & 0x7FFFFFFF
                            )
                            hit = derived_cid == target_cid
                            if not hit and "composer_base" in sptr:
                                sc_base = int(sptr.get("composer_base", 0))
                                sc_cnt = max(1, int(sptr.get("composer_count", 1)))
                                hit = sc_base <= target_cid < sc_base + sc_cnt
                                matched_leased = bool(hit and sc_base >= int(_LT.TIER_COMPOSER_BASE_START))
                            if hit:
                                matched_pid = str(spid)
                                matched_inc = sinc
                    if matched_pid is not None or _attempt > 0:
                        break
                    try:
                        cache.sync_delta()
                    except Exception:  # noqa: BLE001
                        break
                if matched_pid is not None:
                    if log_state is not None and lh_doc is not None:
                        st_t2 = log_state.get(matched_pid)
                        rev_d_t2 = bytes((st_t2 or {}).get("revoke_digest") or _OA.ZERO_DIGEST)
                        rev_min_t2 = int((st_t2 or {}).get("revoke_min_incarnation", 1))
                        t2_revoked = rev_d_t2 != _OA.ZERO_DIGEST and matched_inc >= rev_min_t2
                        adm_d_t2 = bytes((st_t2 or {}).get("admit_digest") or _OA.ZERO_DIGEST)
                        t2_admitted = st_t2 is not None and adm_d_t2 != _OA.ZERO_DIGEST
                    else:
                        t2_revoked = reader.is_revoked(matched_pid, matched_inc)
                        t2_admitted = (not t2_revoked) and reader.is_admitted(matched_pid, matched_inc)
                    if (not t2_revoked) and t2_admitted:
                        if matched_leased:
                            # A real learner names a world size of its leased id plus one (the ids of the
                            # learner tier start at 16,384, far above max_nodes). Bound: the highest id a
                            # live session holds, as the real-hardware lane's check (1e1fd61d1).
                            tier2_bound = min(
                                int(_LT.TIER_COMPOSER_BASE_MAX),
                                max(admitted_count + live_tier2_count, highest_leased + 1),
                            )
                        else:
                            tier2_bound = min(
                                max_nodes,
                                max(
                                    admitted_count + live_tier2_count,
                                    (max(admitted_composers) + 1) if admitted_composers else 0,
                                ),
                            )
                        if claimed_world_size and int(claimed_world_size) > tier2_bound:
                            return (
                                False,
                                tier2_bound,
                                f"world_size {claimed_world_size} exceeds admitted bound {tier2_bound} (max_nodes={max_nodes})",
                            )
                        return True, tier2_bound, ""
            elif _LT.is_enabled(ro):
                # No started session cache on this relay runtime: the real-hardware lane's read of the control
                # store (1e1fd61d1), fail-closed on departure, fence, revocation and a missing admission.
                leased = self._leased_tier_composers_from_store(store, ro, part, reader, lh_doc, log_state)
                if isinstance(leased, str):
                    return False, None, leased
                if int(composer_id) in leased:
                    store_bound = min(int(_LT.TIER_COMPOSER_BASE_MAX), max(admitted_count + 1, max(leased) + 1))
                    if claimed_world_size and int(claimed_world_size) > store_bound:
                        return (
                            False,
                            store_bound,
                            f"world_size {claimed_world_size} exceeds admitted bound {store_bound} (max_nodes={max_nodes})",
                        )
                    return True, store_bound, ""
            return False, None, f"composer {composer_id} is not admitted or has been revoked"
        admitted_bound = min(
            max_nodes,
            max(admitted_count, (max(admitted_composers) + 1) if admitted_composers else 0),
        )
        if claimed_world_size and int(claimed_world_size) > admitted_bound:
            return (
                False,
                admitted_bound,
                f"world_size {claimed_world_size} exceeds admitted bound {admitted_bound} (max_nodes={max_nodes})",
            )
        return True, admitted_bound, ""

    # ------------------------------------------------------------ register --
    @_gen_gated
    def Register(self, request, context):
        if request.relayed:
            # A relayed copy is a peer relay telling this one where a
            # composer lives. Under a sealed relay policy the caller-set
            # flag is honoured only for a proven relay.
            enforced, caller, err = self._verify_relay_caller(context, "Register", request)
            if enforced and caller is None:
                _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
                self._record("register_refused_relay_caller")
                return pb.MembershipResponse(accepted=False, error=f"relay_caller_auth:{err}")
        _oh_reg = self._owner_host_register_check(request, context)
        if _oh_reg:
            _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
            self._record("register_refused_owner_slot")
            return pb.MembershipResponse(accepted=False, error=_oh_reg)
        if _oh_reg is None:
            # Registration decides where a composer's mail goes: under open
            # admission the OWNER of the composer id proves it, before any
            # read of the control store is made for it.  A copy mirrored by a
            # peer relay is held to the same rule: the mirroring relay hands
            # the owner's statement on (see the propagation below), and a
            # relay that proved itself has proven that it is a relay, not that
            # this is a design rule.  A relay is trusted to be available, never
            # for authorship: one relay key must not be able to move any
            # learner's mail.
            _reg_why = self._register_caller_refusal(request, context)
            if _reg_why:
                _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
                self._record("register_refused_caller")
                return pb.MembershipResponse(accepted=False, error=_reg_why)
        oa_ok, oa_bound, oa_err = self._verify_open_admission_register(
            request.run_id,
            int(request.composer_id),
            int(request.world_size or 0),
        )
        if _oh_reg == "":
            # An owner slot is held by an operator host named in the signed
            # map, not by an admitted participant.
            oa_ok, oa_err = True, ""
            if oa_bound is None:
                oa_bound = max(int(request.world_size or 0), 1)
        if not oa_ok:
            _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
            self._record("register_refused_open_admission")
            return pb.MembershipResponse(accepted=False, error=oa_err)
        state = self._run(request.run_id)
        with state.lock:
            if int(request.composer_id) in self._retired_composers(state):
                _said_hooks.who_peer(context, f"composer{int(request.composer_id)}")
                self._record("register_refused_retired")
                return pb.MembershipResponse(
                    accepted=False,
                    error=(
                        f"composer_retired_by_promotion: "
                        f"{request.composer_id} was the outgoing holder "
                        "of a promoted slot block"
                    ),
                )
            existing = state.members.get(request.composer_id)
            # VALIDATE BEFORE COMMIT (Review confirm regression #2): the
            # old order re-admitted a recovered row with the request's
            # weight/node even when the request was then refused.
            if request.world_size:
                if state.world_size and state.world_size != request.world_size:
                    # Join-any-step (2026-09-07): MESH_BACKBONE_WORLD_SIZE_GROWABLE=1
                    # lets a joiner beyond the sealed composer universe GROW
                    # world_size (the run keeps the MAX ever claimed; the owner
                    # modulus is pinned explicitly fleet-wide, so ownership
                    # never moves). Existing members re-registering with their
                    # original, smaller claim stay welcome (Review #7). Default
                    # 0 = the exact match this relay always demanded.
                    growable = os.environ.get("MESH_BACKBONE_WORLD_SIZE_GROWABLE", "0") == "1"
                    if not growable and oa_bound is not None:
                        growable = True
                    if not growable:
                        return pb.MembershipResponse(
                            accepted=False,
                            error=(
                                f"world_size mismatch: run has {state.world_size}, "
                                f"composer {request.composer_id} claims "
                                f"{request.world_size}"
                            ),
                        )
                    self._record(
                        "world_size_grown"
                        if int(request.world_size) > int(state.world_size)
                        else "world_size_smaller_claim_accepted"
                    )
            _new_member = Member(
                composer_id=int(request.composer_id),
                node_id=int(request.node_id),
                weight=float(request.weight),
                region=request.region or self.region,
                last_seen=time.monotonic(),
            )
            if existing is not None:
                # Carry the propagation clock through row replacement
                # (final2 P2: resetting it collapsed the 600s cadence
                # into synchronized re-propagation bursts).
                _new_member.last_propagated = getattr(
                    existing, "last_propagated", 0.0
                )
            state.members[request.composer_id] = _new_member
            if request.world_size:
                # Exact mode: equal to the claim (or the first claim); growable
                # mode: the largest universe ever claimed for this run, bounded by
                # the admitted set when open admission is sealed.
                next_ws = max(int(state.world_size or 0), int(request.world_size))
                if oa_bound is not None:
                    next_ws = min(next_ws, int(oa_bound))
                state.world_size = next_ws
            if request.node_count:
                state.node_count = max(
                    state.node_count, int(request.node_count)
                )
            if existing is None:
                state.membership_epoch += 1
            region_count = len(state.local_members(self.region))
            self._record("registrations")
        # Dest-split: RAM membership is enough for have_all. put_member
        # under sqlite lock 30s (zombie Join flood) made Register throw
        # "database is locked", the fabric adapter swallowed it without
        # an ACK, and trainers hit DEADLINE_EXCEEDED (ae33/ae34).
        if self.store is not None and not self._dest_split_home():
            self.store.put_member(
                run_id=request.run_id, composer_id=int(request.composer_id),
                node_id=int(request.node_id), weight=float(request.weight),
                region=request.region or self.region,
                world_size=int(state.world_size), last_seen=time.time(),
            )
        # Mailbox routing needs a fleet-wide member->region map: an item is
        # only reachable on the backbone its consumer polls, so a backbone
        # that did not know a remote composer would store its mail where
        # nobody looks. Propagate once (peers never re-forward).
        # Dest-split homes list --peer only for the topology digest.
        # Propagating Register to those peers blocked the client RPC on
        # sqlite/fabric (ae33: DEADLINE_EXCEEDED + database is locked)
        # while zombies from dead gens hammered the same DB.
        _prop_due = (
            existing is None
            or getattr(existing, "recovered", False)
            or time.monotonic()
            - getattr(existing, "last_propagated", 0.0)
            > 600.0
        )
        if (
            not request.relayed
            and _prop_due
            and self.peers
            and not self._dest_split_home()
        ):
            # A disk-recovered row is NOT a prior propagation, and one
            # failed propagation must not be final (Review confirm #1 +
            # regression #1): periodic re-registers re-propagate on a
            # 10-minute cadence so a peer that was down eventually learns.
            with state.lock:
                member_row = state.members.get(request.composer_id)
                if member_row is not None:
                    member_row.last_propagated = time.monotonic()
            _prop_md = None
            # A peer applies the same rules: hand it the owner's statement (an
            # owner slot's holder, or the composer's owner), not this relay's word.
            from mesh.runtime.backbone import mailbox_auth as _MA_prop

            _prop_keys = (
                (_MA_prop.POLL_AUTH_METADATA_KEY,) if _oh_reg == "" else (_MA_prop.REGISTER_AUTH_METADATA_KEY,)
            )
            try:
                _prop_md = tuple(
                    (str(k), v) for k, v in (context.invocation_metadata() or ())
                    if str(k).lower() in _prop_keys
                ) or None
            except Exception:  # noqa: BLE001
                _prop_md = None
            self._propagate_membership(request, metadata=_prop_md)
        return pb.MembershipResponse(
            accepted=True,
            membership_epoch=state.membership_epoch,
            world_size=state.world_size,
            region_participants=region_count,
            peer_backbones=self.backbones,
        )

    def _propagate_membership(self, request, *, metadata=None) -> None:
        """Tell peers where this composer lives -- SYNCHRONOUSLY.

        Registration happens once per composer at startup, so blocking briefly
        is cheap, and it buys an unambiguous guarantee: by the time Register
        returns, every reachable backbone can route mail to this composer.
        Propagating in the background instead left a window where a delivery
        could arrive before the route did, and the item would be refused (or,
        worse in an earlier draft, stored where its consumer never polls).

        Best-effort by design: an unreachable peer must not prevent a trainer
        from joining. The registration retries on the client's next call, and
        a delivery for an unknown destination is refused loudly rather than
        stranded.
        """
        forwarded = pb.MembershipRequest()
        forwarded.CopyFrom(request)
        forwarded.relayed = True
        if not forwarded.region:
            # A registration that names no region lives HERE.  Mirrored
            # unchanged, every peer filled in its own region and kept the
            # composer's mail where its owner never polls.
            forwarded.region = self.region
        for endpoint in self.peers:
            try:
                _prop_resp = self._peer_stub(endpoint).Register(
                    forwarded, timeout=self.config.membership_timeout_s,
                    **({"metadata": metadata} if metadata else {}),
                )
                if metadata and not getattr(_prop_resp, "accepted", True):
                    self._record("membership_propagate_refused")
                    logger.warning(
                        "peer %s refused membership for owner slot %d: %s",
                        endpoint, request.composer_id, getattr(_prop_resp, "error", ""),
                    )
                self._record("membership_propagated")
            except grpc.RpcError as exc:
                self._record("membership_propagate_failures")
                logger.warning(
                    "could not propagate membership for composer %d to %s: "
                    "%s -- mail for it will be refused there until it retries",
                    request.composer_id, endpoint, exc.code(),
                )

    # ---------------------------------------------------------- collective --
    def _public_run_sealed(self) -> bool:
        """True on a relay whose run is open to the public: its run object seals open admission or
        a relay policy."""
        from mesh.runtime.backbone import mailbox_auth as _MA

        return _MA.run_object_is_public(self._sealed_run_object())    # the one definition, shared with the client

    def _caller_less_lane_refusal(self, lane: str) -> str:
        """'' or why a lane that has NO caller authentication is closed on this relay: its run is
        open to the public, or its trunk verifier requires signatures.  No learner of such a run
        uses these lanes (trunk offers go to the trunk home, expert items through the mailbox and
        the version log, each with its author's statement); what remains is anyone with a
        connection making the relay buffer and decode."""
        if self._public_run_sealed() or bool(getattr(self._trunk_auth(), "require_auth", False)):
            self._record("unauthenticated_lane_refused")
            self._record(f"unauthenticated_lane_refused:{lane}")
            return f"lane_closed:{lane} has no caller authentication and is closed on a relay of a public or signed run"
        return ""

    @_gen_gated
    def Contribute(self, request_iterator, context):
        _closed = self._caller_less_lane_refusal("Contribute")
        if _closed:
            return pb.ContributeAck(error=_closed)        # before one frame is read
        header = None
        chunks: list[bytes] = []
        received = 0
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is not None:
                    return pb.ContributeAck(
                        error="stream carried more than one header"
                    )
                header = frame.header
                # csrda ingress admission is CUMULATIVE, not header-trust
                # (section 4): reject oversize declarations before buffering
                # and abort a stream that exceeds what it declared.
                if (header.merge or "") == "csrda" and (
                    header.total_bytes > self.config.csrda_max_contrib_bytes
                ):
                    self._record("csrda_oversize_refused")
                    return pb.ContributeAck(
                        error=(
                            "csrda_contribution_oversize: "
                            f"{header.total_bytes} > "
                            f"{self.config.csrda_max_contrib_bytes}"
                        )
                    )
            if frame.payload:
                chunks.append(frame.payload)
                received += len(frame.payload)
                if header is not None and (header.merge or "") == "csrda":
                    declared = header.total_bytes or (
                        self.config.csrda_max_contrib_bytes
                    )
                    if received > min(
                        declared, self.config.csrda_max_contrib_bytes
                    ):
                        self._record("csrda_oversize_refused")
                        return pb.ContributeAck(
                            error="csrda_contribution_oversize: stream "
                            "exceeded its declared size"
                        )
        if header is None:
            return pb.ContributeAck(error="stream carried no header")
        if header.is_partial:
            return pb.ContributeAck(
                error="clients must not set is_partial; use ExchangePartial"
            )
        # R2 lane fence: expert evidence and the scalar/tree planes ride
        # this RPC; a fenced composer's contribution is refused terminally.
        _fence = self._lane_fence_composer(header.run_id, int(header.composer_id))
        if _fence == "lane_fence_unavailable":
            return pb.ContributeAck(error=f"lane_fence_unavailable: composer {header.composer_id} (retry)")
        if _fence:
            self._record("contribute_lane_fenced")
            return pb.ContributeAck(
                error=(
                    f"ownership_fenced: composer {header.composer_id} is "
                    "fenced (pending retirement/remap or retired)"
                )
            )
        self._note_progress(header.run_id, int(header.node_id), "contribute")
        payload = b"".join(chunks)
        if header.total_bytes and len(payload) != header.total_bytes:
            return pb.ContributeAck(
                error=(
                    f"truncated contribution: got {len(payload)} bytes, header "
                    f"declared {header.total_bytes}"
                )
            )
        merge_mode = header.merge or "mean"
        if merge_mode == "fence":
            # Terminality fence (gdn2 canonical drain): atomically either
            # report the committed result exists (commit won) or write a
            # persistent tombstone so no later commit can ever land (fence
            # won). Carries no payload.
            return self._fence_round(header)
        try:
            if merge_mode == "consensus_rda":
                # Sparse, non-linear lane: the payload is a top-k direction
                # plus the exact pre-selection norm, not a dense tensor.
                values = decode_sparse(payload)
            elif merge_mode == "gather":
                # Verbatim relay in rank order. The backbone lane's merge is
                # non-linear and its existing implementation is battle-tested
                # locally, so this mode moves only the TRANSPORT and leaves
                # the algebra untouched -- one transport, zero algorithm risk.
                # Download scales with participants, which is acceptable at
                # this fleet size; `consensus_rda` is the O(1) path for later.
                values = decode_payload(payload, header.dtype or "f32")
            elif merge_mode == "publish":
                # Commit-once single-writer publish (gdn2c prereduce arm):
                # the payload is opaque committed-consensus bytes from the
                # round's reduce leader. Reuses the gather accumulator (one
                # verbatim packet) but completes on FIRST contribution --
                # there is exactly one legal writer, so waiting for a
                # participant set would only add a deadline of latency.
                values = decode_payload(payload, header.dtype or "f32")
            elif merge_mode == "mean":
                values = decode_payload(payload, header.dtype or "f32")
            elif merge_mode == "csrda":
                # Pre-decode triage (Review r2 #3, r3 #2-#3): answer
                # everything answerable WITHOUT the expensive decode in one
                # look at round state.
                #  (a) terminal/retired keys: the deterministic "round
                #      already committed" is returned BEFORE decoding -- a
                #      flooder hammering a known-terminal key costs the
                #      relay a dict lookup, not a full CSRC parse (the old
                #      bypass skipped only the limiter and left the decode
                #      as an unmetered amplifier);
                #  (b) already-folded origins: the idempotent duplicate ack
                #      is returned without decode OR quota, so a lost-ACK
                #      retry can never be backpressured into replaying an
                #      included round as excluded;
                #  (c) admission quota is ATTEMPT-based: every request
                #      that would reach the decode consumes it -- round
                #      creation AND first-folds into existing live rounds
                #      (the decode is the metered amplifier; rejected
                #      attempts never join contributor sets and could
                #      otherwise repeat forever). Only the pre-decode
                #      duplicate/terminal answers above skip it.
                # Residual race, stated honestly: a retry of a FIRST
                # contribution still mid-decode sees no round yet and can
                # be rate-refused at the cap; that needs an origin already
                # 3x over the compliant rate AND a retry landing inside a
                # sub-second decode window (client retry spacing is the
                # full RPC deadline), and its outcome is the documented
                # bounded section 5.3 replay-after-included deviation --
                # counted, self-limiting, never silent.
                _triage_state = self._run(header.run_id)
                # Round-map lookup under state.lock ONLY -- rnd.lock is
                # taken AFTER releasing it (the `_fold` pattern): holding
                # the run lock while waiting on a round lock whose holder
                # is mid-fold or serializing a CSRP would convoy Poll/
                # Deliver/Health and every other round behind one retry
                # (Review r4 #3 -- the 2026-08-04 freeze invariant).
                with _triage_state.lock:
                    _rnd = _triage_state.rounds.get(header.round_key)
                    _retired = _rnd is None and self._round_is_retired(
                        _triage_state, header.round_key
                    )
                _dup_ack = None
                _terminal = False
                # Confinement (Review r4 #2): the shortcuts speak ONLY for
                # csrda rounds. A csrda-framed request colliding with a
                # live mean/gather round falls through to the decode and
                # the algebra guard in _fold; a retired key is trusted as
                # csrda only by its minted "csrda" prefix (we mint the
                # keys), else it too falls through.
                if _rnd is not None and _rnd.merge == "csrda":
                    with _rnd.lock:
                        _local = _rnd.local
                        # The pre-decode duplicate ack fires ONLY on an
                        # exact stored (composer, box) PAIR from a direct
                        # fold (Review r4 #4 / r5: two independent
                        # membership sets form a Cartesian product -- with
                        # 107/7 and 108/8 folded, a forged 107-under-8
                        # passed both. An unproven pairing -- including
                        # every origin that arrived via an absorbed
                        # regional partial, whose wire lists are
                        # independently sorted -- takes the fully
                        # validated decode path, where the identity checks
                        # NACK conflicts fatally).
                        if (
                            int(header.composer_id),
                            int(header.node_id),
                        ) in getattr(_local, "contributor_pairs", ()):
                            _dup_ack = pb.ContributeAck(
                                round_key=header.round_key,
                                committed=_rnd.committed is not None,
                                contributors=len(_local.contributors),
                            )
                        elif (
                            _rnd.committed is not None
                            or _rnd.fenced
                            or _rnd.committing
                            or _rnd.partial_frozen
                        ):
                            _terminal = True
                elif _retired and header.round_key.startswith("csrda"):
                    _terminal = True
                if _dup_ack is not None:
                    self._record("duplicate_contributions")
                    return _dup_ack
                if _terminal:
                    return pb.ContributeAck(
                        round_key=header.round_key,
                        error="round already committed",
                        inclusion=self._inclusion_code(_rnd, header),
                    )
                # Admission quota for EVERY attempt that could decode-and-
                # fold -- creation AND first-fold into an existing live
                # round (Review r4 #1: limiting creation alone left the
                # decode an unmetered amplifier against live rounds, and
                # geometry/topology-rejected attempts never join the
                # contributor sets, so they could repeat forever). The
                # duplicate/terminal shortcuts above are what make this
                # safe for lost-ACK retries.
                limited = self._csrda_rate_limited(header)
                if limited is not None:
                    return pb.ContributeAck(error=limited)
                # Opaque to the generic decode: parsed and validated in full
                # by the accumulator (two-pass, never half-folds). Decoded
                # OUTSIDE every lock -- it is the expensive step.
                try:
                    values = csrda_wire.decode_contribution(payload)
                except csrda_wire.CsrdaWireError as exc:
                    self._record("csrda_malformed_contributions")
                    return pb.ContributeAck(
                        error=f"csrda_malformed_contribution: {exc}"
                    )
            else:
                return pb.ContributeAck(
                    error=f"unknown merge mode {merge_mode!r}"
                )
        except MergeError as exc:
            return pb.ContributeAck(error=str(exc))

        state = self._run(header.run_id)
        self._touch_member(state, header.composer_id)
        try:
            rnd, committed_now = self._fold(state, header, values, merge_mode)
        except DuplicateContribution:
            # A retry after a lost ack. The contribution is already folded, so
            # report success rather than failing a sender that did the right
            # thing -- otherwise it retries forever against a round that is
            # already correct. inclusion=1: same digest (or legacy no-digest).
            self._record("duplicate_contributions")
            with state.lock:
                rnd = state.rounds.get(header.round_key)
            return pb.ContributeAck(
                round_key=header.round_key,
                committed=bool(rnd and rnd.committed is not None),
                contributors=len(rnd.local.contributors) if rnd else 0,
                inclusion=1,
            )
        except ContributionIdentityChanged as exc:
            self._record("contribution_identity_changed")
            return pb.ContributeAck(
                round_key=header.round_key, error=str(exc), inclusion=0
            )
        except MergeError as exc:
            self._record("contribution_errors")
            inclusion = 0
            if "already committed" in str(exc):
                with state.lock:
                    rnd = state.rounds.get(header.round_key)
                inclusion = self._inclusion_code(rnd, header)
            return pb.ContributeAck(
                round_key=header.round_key, error=str(exc), inclusion=inclusion
            )

        self._record("contributions")
        self._record("contribution_bytes", float(len(payload)))
        self._maybe_ship_partial(state, rnd)
        if committed_now:
            self._record("rounds_committed")
        included_now = False
        digest = bytes(getattr(header, "contrib_digest", b"") or b"")
        if digest and rnd.committed is not None:
            included_now = self._inclusion_code(rnd, header) == 1
        return pb.ContributeAck(
            round_key=header.round_key,
            committed=rnd.committed is not None,
            contributors=len(rnd.local.contributors),
            inclusion=1 if included_now or rnd.committed is None else self._inclusion_code(rnd, header),
        )

    @staticmethod
    def _inclusion_code(rnd, header) -> int:
        """0 unknown, 1 included, 2 excluded, 3 terminal-excluded."""
        digest = bytes(getattr(header, "contrib_digest", b"") or b"")
        if not digest or rnd is None:
            if rnd is not None and (rnd.fenced or getattr(rnd, "committing", False)):
                return 2
            return 0
        blob = bytes(getattr(rnd, "included_digests", b"") or b"")
        if not blob:
            getter = getattr(getattr(rnd, "local", None), "included_blob", None)
            if callable(getter):
                blob = bytes(getter() or b"")
        if blob:
            from mesh.runtime.fabric.digest import inclusion_of

            if inclusion_of(digest, blob):
                return 1
        if rnd.fenced:
            return 3
        if rnd.committed is not None or rnd.committing:
            return 2
        return 0

    @staticmethod
    def _accumulator_has_content(local) -> bool:
        """Whether an accumulator holds ANY contributor mass.

        Covers all three shapes: contributor-set lanes (mean/gather/
        publish/consensus_rda expose `.contributors`), weighted lanes
        (`.weight`), and csrda (`.n_contrib`). A round/partial with none
        of these is a cache shell or wire echo -- it can neither merge
        nor commit, only poison (gen-15).
        """
        if getattr(local, "contributors", None):
            return True
        try:
            if float(getattr(local, "weight", 0.0) or 0.0) > 0.0:
                return True
        except (TypeError, ValueError):
            pass
        return int(getattr(local, "n_contrib", 0) or 0) > 0

    def _ensure_evicted_gdn2c_marker(self, state, key: str, rnd) -> None:
        """gen-20 (the MEASURED terminal member of the gridlock family):
        RAM eviction of a COMMITTED gdn2c round must leave a DURABLE
        consumable row behind AT EVICTION TIME, never at store-TTL cleanup
        hours later. The slowest-starting box contributes ~100s late, gets
        'already committed', and its fetch then found NOTHING -- the RAM
        copy evicted, no marker until cleanup -- so FetchResult served
        NOT_READY for hours, the exchange future neither completed nor
        failed, recovery never engaged, and the box settled ZERO rounds
        from launch. put_round is INSERT-OR-IGNORE at the rounds-table
        linearization point: when the commit's real bytes were durably
        stored (the normal case) this is a no-op and the bytes keep
        serving for the full retention window; the marker lands exactly
        when no durable row exists (persist failure, cleanup race) -- the
        client consumes it as CommittedResultEvicted -> lockstep miss."""
        if (
            self.store is None
            or rnd.committed is None
            or not key.startswith("rda-gather-gdn2c")
        ):
            return
        try:
            self.store.put_round(
                run_id=state.run_id,
                round_key=key,
                dtype="expired",
                payload=b"",
                weight=float(rnd.committed_weight or 0.0),
                contributors=int(rnd.committed_contributors or 0),
                committed_at=time.time(),
            )
        except Exception:  # noqa: BLE001 - eviction must not fail on I/O
            logger.exception(
                "evicted-commit marker persistence failed for %s", key
            )

    def _lane_deadlines_s(
        self, round_key: str, merge_mode: str
    ) -> tuple[float, float]:
        """(accept_s, commit_s) for one round's lane (fix C).

        Acceptance keeps each lane's historical deadline semantics
        (csrda S / gdn2c lane deadline / plane deadline / generic).
        Commit extends it ONLY for the cross-relay merged lanes: csrda
        +90s (measured ~45s inter-relay partial hop + serialize/merge
        margin) and gdn2c +45s (hop). The default lag is min(lag, accept)
        -- the full margin at every production accept, proportional at
        harness scales, and a built-in commit <= 2 x accept clamp (client
        chains assume it). Every other lane commits at acceptance,
        exactly as before; commit is clamped >= accept either way: a
        shorter commit clock would guarantee deadline commits that
        exclude in-window contributors.
        """
        if merge_mode == "gather" and self._manifest_owners(round_key):
            # Startup integrity rendezvous only; never borrow live-lane grace.
            accept_s = float(self.config.manifest_deadline_s)
            if not math.isfinite(accept_s) or not 0 < accept_s <= 1800:
                raise MergeError("manifest deadline must be finite and within (0, 1800]")
            commit_s = accept_s
        elif merge_mode == "csrda":
            accept_s = (
                self.config.csrda_deadline_s or self.config.round_deadline_s
            )
            commit_s = self.config.csrda_commit_deadline_s or (
                accept_s + min(90.0, accept_s)
            )
            # WP F: the trunk lane's clocks follow the measured period
            # (H stays 24; seconds scale). Tree planes keep their sealed
            # intra-step-jitter deadlines.
            _cf = self._cadence_factor()
            accept_s = float(accept_s) * _cf
            commit_s = float(commit_s) * _cf
        elif merge_mode == "mean":
            accept_s = (
                self.config.plane_deadline_s or self.config.round_deadline_s
            )
            commit_s = accept_s
        elif round_key.startswith("rda-gather-gdn2c"):
            # v14 skew-sized lane deadline. The v16 "committer waits the
            # chained 2x" doubling is GONE: it was a coarse proxy for the
            # exact thing the epoch-anchored commit deadline now states
            # (partials ship at the ORIGIN's accept close and need the hop
            # to arrive), and it only ever covered the committer's own
            # restart -- not a partial arriving after that restart expired.
            accept_s = (
                self.config.gdn2c_deadline_s or self.config.round_deadline_s
            )
            commit_s = self.config.gdn2c_commit_deadline_s or (
                accept_s + min(45.0, accept_s)
            )
        else:
            accept_s = self.config.round_deadline_s
            commit_s = accept_s
        return float(accept_s), float(max(commit_s, accept_s))

    @staticmethod
    def _anchored_deadlines(
        epoch_wall: float, accept_s: float, commit_s: float
    ) -> tuple[float, float]:
        """Monotonic (accept_deadline, deadline) anchored to the COMMON
        round epoch. A round adopted late (partial-created committer
        round) gets only the REMAINDER of the fleet-wide window, never a
        fresh restart -- and a window already expired clamps to now, so
        the next sweep/commit attempt resolves it immediately (a late
        partial still merges: it landed before the commit ran)."""
        now_wall = time.time()
        now_mono = time.monotonic()
        return (
            now_mono + max(0.0, (epoch_wall + accept_s) - now_wall),
            now_mono + max(0.0, (epoch_wall + commit_s) - now_wall),
        )

    def _adopt_round_epoch(self, rnd: Round, epoch_wall: float) -> None:
        """Min-update a live round's epoch from a partial's carried stamp.

        Caller holds rnd.lock. The clocks only ever move EARLIER (toward
        the true fleet-wide round birth); a later stamp never extends a
        window that peers already consider closing.
        """
        if epoch_wall <= 0.0:
            return
        if rnd.epoch and epoch_wall >= rnd.epoch:
            return
        rnd.epoch = float(epoch_wall)
        accept_s, commit_s = self._lane_deadlines_s(rnd.round_key, rnd.merge)
        accept_deadline, deadline = self._anchored_deadlines(
            rnd.epoch, accept_s, commit_s
        )
        rnd.accept_deadline = min(
            rnd.accept_deadline or accept_deadline, accept_deadline
        )
        rnd.deadline = min(rnd.deadline, deadline)

    def _fold(self, state: RunState, header, values, merge_mode: str = "mean"):
        sparse = merge_mode == "consensus_rda"
        csrda = merge_mode == "csrda"
        manifest_owners = self._manifest_owners(header.round_key)
        if manifest_owners:
            if merge_mode != "gather" or manifest_owners != state.node_count:
                raise MergeError("manifest owner cohort differs from declared grid")
            member = state.members.get(int(header.composer_id))
            if (member is None or member.node_id != int(header.node_id)
                    or not 0 <= member.node_id < manifest_owners or member.weight <= 0):
                raise MergeError("manifest contributor is not a declared owner")
        if csrda:
            # Fail-closed preconditions (WSC_CSRDA_MERGE.md section 4):
            # the lane is meaningless without durability, and a relay whose
            # backbone set disagrees with the fleet's launch config must not
            # serve a single csrda round.
            if self.store is None:
                raise MergeError(
                    "csrda_refused_storeless: set MESH_BACKBONE_STORE"
                )
            if int(values.topology_digest) != self._topology_digest:
                self._record("csrda_topology_mismatch")
                raise MergeError(
                    "csrda_topology_mismatch: client authority "
                    f"{values.topology_digest:#x} != relay "
                    f"{self._topology_digest:#x}"
                )
            numel = sum(int(key.numel) for key in values.keys)
        else:
            numel = int(values["numel"]) if sparse else int(values.size)
        # state.lock guards ONLY round-map membership. Absorbing the payload
        # happens under the round's own lock, so a fat contribution to one
        # round never stalls Poll/Deliver/Health or any other round. The
        # run-wide-lock version of this froze both backbones for ~2 minutes
        # at the first outer sync and the fleet killed itself on heartbeat
        # staleness (2026-08-04 22:53:53).
        with state.lock:
            rnd = state.rounds.get(header.round_key)
            if rnd is None and self._round_is_retired(state, header.round_key):
                # Terminality: the key already lived and left (evicted,
                # crash-recovered, or fenced). Recreating it would
                # eventually deadline-commit a SECOND result under an
                # identity peers may have already applied or classified as
                # missed. Same answer a late arrival to a live committed
                # round gets, so clients need no new handling.
                raise MergeError("round already committed")
            if rnd is None:
                if csrda:
                    open_csrda = sum(
                        1 for existing in state.rounds.values()
                        if existing.merge == "csrda"
                        and existing.committed is None
                        and not existing.fenced
                    )
                    if open_csrda >= self.config.csrda_max_active:
                        # Bounded memory beats optimism: refuse CREATION,
                        # client treats it as retryable and the delta stays
                        # in EF (section 4).
                        self._record("csrda_backpressure")
                        raise MergeError(
                            "csrda_backpressure: "
                            f"{open_csrda} open csrda rounds"
                        )
                if merge_mode == "publish" and self.store is None:
                    # Same fail-closed rule as the fence: publish is
                    # commit-once and fence-arbitrated, which is only
                    # sound with a durable linearization point. A
                    # storeless relay must refuse rather than serve a
                    # result that can vanish across restart/eviction with
                    # no definitive tombstone.
                    self._record("publish_refused_storeless")
                    raise MergeError(
                        "publish requires a durable store; this relay is "
                        "storeless (set MESH_BACKBONE_STORE)"
                    )
                # Fix C: (accept, commit) per lane, anchored at THIS
                # round's birth (a direct-contribution round IS the origin
                # -- its first fold defines the fleet-wide epoch unless a
                # partial later carries an earlier one). The v16 gdn2c
                # committer 2x doubling that lived here is folded into the
                # explicit commit deadline (see _lane_deadlines_s).
                accept_s, commit_s = self._lane_deadlines_s(
                    header.round_key, merge_mode
                )
                epoch_wall = time.time()
                rnd = Round(
                    round_key=header.round_key,
                    numel=numel,
                    dtype="opaque" if csrda else (header.dtype or "f32"),
                    created_at=time.monotonic(),
                    accept_deadline=time.monotonic() + accept_s,
                    epoch=epoch_wall,
                    deadline=time.monotonic() + commit_s,
                    local=(
                        CsrdaAccumulator.from_contribution(values)
                        if csrda
                        else SparseRDAAccumulator(
                            numel,
                            max_amplification=(
                                header.max_amplification or 4.0
                            ),
                        )
                        if sparse
                        else (
                            GatherAccumulator(numel)
                            if merge_mode in ("gather", "publish")
                            else Accumulator.empty(numel)
                        )
                    ),
                    merge=merge_mode,
                )
                state.rounds[header.round_key] = rnd
                self._evict_rounds(state)
        with rnd.lock:
            if rnd.merge != merge_mode:
                # Two merge algebras for one round key would give different
                # answers to different peers. Refuse rather than pick one.
                raise MergeError(
                    f"round {header.round_key} is {rnd.merge!r}, contribution "
                    f"claims {merge_mode!r}"
                )
            if rnd.merge == "csrda" and rnd.partial_frozen:
                raise MergeError("round already committed")
            if rnd.committed is not None or rnd.committing or rnd.fenced:
                # Late arrival. Refuse rather than mutate a committed round --
                # peers already applied these bytes. The sender keeps its delta
                # and re-offers next round (error feedback), so nothing is lost.
                # `committing` gets the same answer: the merge snapshot is
                # already taken, so folding now would silently vanish.
                raise MergeError("round already committed")
            if (
                rnd.merge == "gather"
                and rnd.partial_shipped
                and len(self.backbones) > 1
                and not self._is_committer(rnd.round_key)
            ):
                # Fix C acceptance close: this region's partial already
                # shipped (accept deadline or region completion), so a fold
                # here can never reach the committer -- accepting it would
                # silently fake inclusion until the commit bitmap says
                # otherwise. Refuse LOUDLY instead; the sender's EF
                # re-offers exactly as for any excluded contribution.
                # (csrda's partial_frozen guard above is this same rule;
                # the committer's own region keeps accepting until the
                # commit clock -- its local accumulator merges directly.)
                self._record("contributions_after_accept_close")
                raise MergeError(
                    "round contributions closed (regional partial shipped "
                    "at the accept deadline)"
                )
            if (
                rnd.merge == "publish"
                and len(rnd.local.contributors) > 0
                and int(header.composer_id) not in rnd.local.contributors
            ):
                # SINGLE WRITER: a publish round's first payload is the
                # round. A second composer's bytes must never concatenate
                # into (or race) a commit-once result -- it gets the same
                # terminal answer a late gather contribution gets.
                self._record("publish_second_writer_refused")
                raise MergeError("round already committed")
            if csrda:
                # Triple identity (section 4.8): registered member's node ==
                # gRPC header node == blob box, else the accumulator NACKs.
                member = state.members.get(int(header.composer_id))
                if member is not None and int(member.node_id) != int(
                    header.node_id
                ):
                    self._record("csrda_identity_conflicts")
                    raise MergeError(
                        "csrda_identity_conflict: registered node "
                        f"{member.node_id} != header node {header.node_id}"
                    )
                rnd.local.add(
                    values,
                    composer_id=header.composer_id,
                    node_id=header.node_id,
                )
            elif sparse or merge_mode in ("gather", "publish"):
                rnd.local.add(
                    values,
                    composer_id=header.composer_id,
                    contrib_digest=bytes(getattr(header, "contrib_digest", b"") or b""),
                )
            else:
                rnd.local.add(
                    values,
                    weight=header.weight,
                    composer_id=header.composer_id,
                    contrib_digest=bytes(getattr(header, "contrib_digest", b"") or b""),
                )
        # COMMENT-VS-BEHAVIOR FIX (fix C rider; review perf-r2 flagged the
        # stale v16 text here claiming "no early partial ship"): behavior
        # is, and remains, SHIP EARLY WHEN THE REGION IS COMPLETE --
        # Contribute() calls _maybe_ship_partial after every successful
        # fold, and that helper ships the moment the region's expected
        # node set has all reported (or immediately for single-writer
        # publish rounds); otherwise the partial waits for the SWEEP at
        # the region's ACCEPT deadline (fix C: rnd.accept_deadline, the
        # proven PLANE_DEADLINE_S mechanism). What v16 actually removed --
        # and what stays removed -- is the per-fold unconditional ship of
        # publish fan-out (the v15 regression: zero relay commits from b4,
        # relay_d's mailbox at 7.2 GB behind starved consumers; WSC 12.4b),
        # plus the early partial_shipped latch that starved the sweep's
        # fuller ship. Ship-once is enforced by _shipped_partial_rounds.
        self._note_lane_progress(state, rnd, header)
        return rnd, self._try_commit(state, rnd)

    def _note_lane_progress(self, state: RunState, rnd: Round, header) -> None:
        boundary = lane_boundary(rnd.round_key)
        if boundary is None:
            return
        node = int(getattr(header, "node_id", -1))
        if node < 0:
            member = state.members.get(int(header.composer_id))
            if member is None:
                return
            node = int(member.node_id)
        key = (lane_family(rnd.round_key), node)
        with state.lock:
            prev = state.lane_last_boundary.get(key, -1)
            if boundary > prev:
                state.lane_last_boundary[key] = boundary

    @staticmethod
    def _manifest_owners(round_key: str) -> int:
        match = re.fullmatch(r"rda-gather-manifest-.+-owners([1-9][0-9]*)-(?:len|payload)", round_key)
        return int(match.group(1)) if match else 0

    def _manifest_complete(self, state: RunState, rnd: Round) -> bool:
        expected = self._manifest_owners(rnd.round_key)
        with state.lock:
            members = dict(state.members)
        with rnd.lock:
            contributors = set(rnd.local.contributors)
            for partial in rnd.peer_partials.values():
                contributors.update(partial.contributors)
        nodes = {members[c].node_id for c in contributors if c in members}
        return len(contributors) == expected and nodes == set(range(expected))

    def _region_complete(self, state: RunState, rnd: Round) -> bool:
        """Have all this region's CONTRIBUTORS reported for this round?

        Expectation is per NODE, not per composer. Every rank registers (each
        needs its own mailbox), but only one rank per node drives the
        collective planes -- so a region with 16 registered composers across 2
        nodes sees exactly 2 contributions per round, forever. Demanding all
        16 meant the region never completed and EVERY round fell through to
        the deadline: measured at ~25% outright result timeouts and a visibly
        worse loss curve, because a quarter of the merges never happened and
        the boxes drifted apart.

        The startup race still has to be handled -- during registration a
        region can briefly know about one node and close a round on it alone
        -- so completion also waits until every NODE has joined.

        That guard used to count members against `world_size`, which counts
        logical COMPOSERS. Only one rank per node drives the collective planes,
        so a 24-composer run registers as few as 6 members (3 drivers + 3
        supervisors) and `6 < 24` was never satisfiable: completion could not
        fire, and EVERY round sat until its deadline instead. The merges were
        still correct -- all contributors were present by then -- so nothing
        raised; the only symptom was ~120s of staleness on every merge, which
        silently replaced the configured W2/W4 family windows as the real sync
        cadence. Compare in the same unit the completion test uses: nodes.
        """
        manifest_owners = self._manifest_owners(rnd.round_key)
        if manifest_owners:
            # Registration/liveness shrink must never turn startup into a subset.
            with state.lock:
                owner_members = {c: m for c, m in state.members.items()
                                 if 0 <= m.node_id < manifest_owners and m.weight > 0}
                if {m.node_id for m in owner_members.values()} != set(range(manifest_owners)):
                    return False
                regional = {m.node_id for m in owner_members.values()
                            if len(self.backbones) == 1 or self._dest_split_home()
                            or m.region == self.region}
                arrived = {owner_members[c].node_id for c in rnd.local.contributors
                           if c in owner_members}
            return regional.issubset(arrived)
        with state.lock:
            # weight > 0 only: supervisors register as weight-0 members so
            # the backbone knows the fleet's shape, but they never contribute
            # to a round. Counting one as an EXPECTED contributor manufactures
            # a phantom node that can never report, and every round on its
            # region silently waits out the full deadline.
            # Dest-split plane home: trainers all Contribute here
            # regardless of MESH_BACKBONE_REGION. Peered hashed-gather
            # tests leave the env unset and keep the regional filter.
            same_region_only = (
                len(self.backbones) > 1 and not self._dest_split_home()
            )
            expected_nodes = {
                m.node_id for m in state.members.values()
                if (not same_region_only or m.region == self.region)
                and m.weight > 0.0
                and getattr(m, "live", True)
            }
            # weight > 0 here too (learner contract, GLOBAL_FLEET_PLAN.md):
            # this set feeds the `known < node_count` boot guard below, which
            # holds completion until every CONTRIBUTING node has registered.
            # Weight-0 members (supervisors, learner trainers) counting as
            # "known" would defeat that guard at boot -- 14 registered
            # learners would unblock completion while an owner box is still
            # coming up -- and their live-flag churn must never gate rounds.
            known_nodes = {
                m.node_id
                for m in state.members.values()
                if getattr(m, "live", True) and m.weight > 0.0
            }
            contributor_nodes = {
                state.members[c].node_id
                for c in rnd.local.contributors
                if c in state.members
            }
            # CSRDA identity is box_id (= node). Composers alone miss a
            # WAN-rank fold whose composer is not yet in `members`.
            boxes = getattr(rnd.local, "contributor_boxes", None)
            if boxes:
                contributor_nodes |= {int(b) for b in boxes}
            node_count = state.node_count
            # Boot latch, ATOMIC with this snapshot (Review final-round
            # #3): latch and read under the same lock so a stale 2-of-3
            # known set can never pair with another thread's fresh latch
            # and complete while omitting a just-registered node.
            if (
                node_count
                and len(known_nodes) >= node_count
                and not state.completion_boot_passed
            ):
                state.completion_boot_passed = True
            boot_passed = state.completion_boot_passed
        if not expected_nodes:
            return False
        if node_count and len(known_nodes) < node_count and not boot_passed:
            return False
        # Post-boot shrink (ejection/park): survivors carry completion —
        # a live-but-absent expected node still blocks via issubset.
        return expected_nodes.issubset(contributor_nodes)

    def _missing_live_contributor_nodes(
        self, state: RunState, rnd: Round
    ) -> list[int]:
        """Live nodes we should still wait for on this round.

        Trailers more than MESH_BACKBONE_LIVE_LANE_LAG boundaries behind
        on this lane are excluded: they cannot contribute, and waiting
        the full live grace for them stalls every later round.
        """
        with state.lock:
            expected = {
                m.node_id
                for m in state.members.values()
                if m.weight > 0.0 and getattr(m, "live", True)
            }
            got = {
                state.members[c].node_id
                for c in rnd.local.contributors
                if c in state.members
            }
            # csrda tracks box_id (= node) separately from composer ids.
            # Counting only composers that are already in `members` made
            # 4-contributor rounds look empty (missing=[0,1,2,3]) and
            # burn LIVE_COMMIT_GRACE before commit.
            boxes = getattr(rnd.local, "contributor_boxes", None)
            if boxes:
                got |= {int(b) for b in boxes}
            # Content often lands in forwarded partials first (the
            # committer's local acc is still empty). Ignoring those
            # boxes made 3-contributor rounds wait a full grace with
            # missing=[0,1,2,3] (relay_c ae18 f8b2).
            for partial in rnd.peer_partials.values():
                pboxes = getattr(partial, "contributor_boxes", None)
                if pboxes:
                    got |= {int(b) for b in pboxes}
                for cid in getattr(partial, "contributors", ()) or ():
                    member = state.members.get(cid)
                    if member is not None:
                        got.add(member.node_id)
            family = lane_family(rnd.round_key)
            last = {
                node: bound
                for (fam, node), bound in state.lane_last_boundary.items()
                if fam == family
            }
        lag = int(os.environ.get("MESH_BACKBONE_LIVE_LANE_LAG", "8") or 8)
        return live_nodes_waiting(
            expected=expected,
            arrived=got,
            last_boundary=last,
            this_boundary=lane_boundary(rnd.round_key),
            lag=lag,
        )

    def _warn_if_node_identity_collapsed(
        self, state: RunState, rnd: Round, merged
    ) -> None:
        """Flag the all-composers-claim-one-node misconfig -- ON EXPIRY only.

        First version of this check fired whenever exactly one node had
        contributed SO FAR, which is the normal transient on every healthy
        round -- 39 warnings on a perfectly working fleet. The real signature
        needs the deadline to have passed with contributors still collapsed
        onto a single node while the run spans several: that round can never
        complete, costs a full deadline every time, and looks healthy in every
        contributor count.
        """
        with state.lock:
            node_count = state.node_count
            contributor_nodes = {
                state.members[c].node_id
                for c in merged.contributors
                if c in state.members
            }
        if node_count > 1 and len(contributor_nodes) == 1:
            self._record("rounds_blocked_by_node_identity")
            # gen-15 rewording: the OLD text blamed "composers not
            # declaring their node id" unconditionally, which misdiagnosed
            # a legitimately skewed fleet (one fast box minting boundaries
            # its peers are many steps away from feeding -- every
            # contributor really is on one node) as a config bug during a
            # live gridlock triage. Distinguish the two by the committed
            # contributor count: several composers collapsing onto ONE
            # node id is the misconfig; a single contributor is ordinary
            # step skew, committed 1/N by the commit-deadline bound
            # exactly as designed.
            if rnd.committed_contributors > 1:
                logger.warning(
                    "round %s deadline-committed with %d contributors ALL "
                    "claiming node %s while the run declares %d nodes -- "
                    "composers are probably not declaring their node id, "
                    "which pins every round to its deadline",
                    rnd.round_key, rnd.committed_contributors,
                    sorted(contributor_nodes), node_count,
                )
            else:
                logger.info(
                    "round %s deadline-committed with only node %s "
                    "contributing (%d declared): peers are behind (step "
                    "skew) -- the commit-deadline bound resolved it 1/%d "
                    "as designed",
                    rnd.round_key, sorted(contributor_nodes), node_count,
                    node_count,
                )

    def _maybe_ship_partial(self, state: RunState, rnd: Round) -> None:
        """Forward this region's partial to the round's committer."""
        if self._is_committer(rnd.round_key) or len(self.backbones) == 1:
            return
        if not self._accumulator_has_content(rnd.local):
            # gen-15 gridlock chain, link 1: an EMPTY accumulator has
            # nothing to forward -- but fence cache-shells (merge="gather",
            # GatherAccumulator(0), minted so FetchResult's committer pull
            # engages) were sweep-shipped as empty gather partials. On the
            # committer those bounced off live publish rounds ("round is
            # publish, partial claims gather" -- the recurring b124-pr
            # warning) or, worse, MINTED a zero-contributor round under
            # the "-pr" key that could never commit ("cannot gather an
            # empty round") and never die -- a bare-expiry round spinning
            # the sweep forever. Nothing legitimate ships empty.
            self._record("partials_skipped_empty")
            return
        # Membership check first (takes state.lock internally), THEN the
        # round's own lock -- never nested, so the order cannot invert.
        # Serializing the partial holds only rnd.lock: a fat outer-lane blob
        # blocks late folds into THIS round, never the mailbox or other
        # rounds.
        if rnd.merge == "gather":
            # Strict all-gather (manifest / RDA) cannot ship a regional
            # subset at the accept clock: startup skew is minutes (compile
            # + CUDA-graph capture) and a 120s ship latches partial_shipped
            # so the late boxes are refused. Wait for every known regional
            # node; the committer still tombstones at rnd.deadline.
            ready = self._region_complete(state, rnd)
        else:
            ready = (
                self._region_complete(state, rnd)
                # Fix C: the partial ships at the ACCEPT deadline -- the commit
                # clock (rnd.deadline) is the committer's merge window, and
                # holding the partial until then would eat the very hop margin
                # the dual deadline exists to fund.
                or time.monotonic() >= (rnd.accept_deadline or rnd.deadline)
                # Publish rounds have exactly one writer; the fold that just
                # landed IS the round -- forward immediately, never wait a
                # region out.
                or rnd.merge == "publish"
            )
        if not ready:
            return
        if rnd.merge == "csrda":
            # csrda partials: serialized INSIDE the ship worker under a small
            # semaphore, once per ship thread (WSC_CSRDA_MERGE.md section 4):
            # blob content stays stable across the retry loop (so an
            # ack-lost retry dedupes by content hash instead of tripping the
            # conflict guard) while outbound transients stay bounded at
            # semaphore x fragment size.
            with rnd.lock:
                if rnd.partial_shipped or rnd.committed is not None:
                    return
                rnd.partial_shipped = True
            target = self.committer_for(rnd.round_key)
            _mesh_threads.Thread(
                target=self._ship_partial_csrda,
                args=(state.run_id, rnd.round_key, target, rnd),
                name="backbone-ship-csrda",
                daemon=True,
            ).start()
            return
        # v16 HARD ship-once: the per-Round latch below dies with the
        # object (eviction + late recreation re-armed it); this key
        # survives, is NEVER reset by folds or adoption, and the receiver
        # digest-dedupes as the second layer.
        ship_key = (state.run_id, rnd.round_key)
        if self._shipped_partial_rounds.get(ship_key):
            return
        with rnd.lock:
            if rnd.partial_shipped or rnd.committed is not None:
                return
            rnd.partial_shipped = True
            blob = rnd.local.to_partial_bytes()
            merge_mode = rnd.merge
            numel = rnd.numel
            dtype = rnd.dtype
        self._shipped_partial_rounds[ship_key] = True
        while len(self._shipped_partial_rounds) > 8192:
            self._shipped_partial_rounds.popitem(last=False)
        target = self.committer_for(rnd.round_key)
        _mesh_threads.Thread(
            target=self._ship_partial,
            args=(state.run_id, rnd.round_key, target, blob, numel, dtype,
                  merge_mode),
            kwargs={"round_epoch": rnd.epoch},
            name="backbone-ship",
            daemon=True,
        ).start()

    def _ship_partial_csrda(
        self, run_id: str, round_key: str, target: str, rnd: "Round"
    ) -> None:
        with self._csrda_ship_semaphore:
            with rnd.lock:
                if rnd.committed is not None or rnd.fenced:
                    # Fenced covers the queued-worker race: a terminal
                    # release empties the accumulator arrays, and
                    # serializing them would raise out of this thread.
                    return
                rnd.partial_frozen = True
                try:
                    blob = rnd.local.to_partial_bytes(
                        source_relay=self.backbone_self
                    )
                except (MergeError, csrda_wire.CsrdaWireError) as exc:
                    logger.warning(
                        "csrda partial for %s could not serialize: %s",
                        round_key, exc,
                    )
                    return
            self._ship_partial(
                run_id, round_key, target, blob, rnd.numel, "opaque",
                "csrda", round_epoch=rnd.epoch,
            )

    def _ship_partial(
        self, run_id: str, round_key: str, target: str, blob: bytes,
        numel: int, dtype: str, merge_mode: str = "mean",
        round_epoch: float = 0.0,
    ) -> None:
        def frames():
            head = pb.Header(
                run_id=run_id,
                round_key=round_key,
                dtype=dtype,
                total_bytes=len(blob),
                is_partial=True,
                merge=merge_mode,
                # Fix C epoch propagation: the ORIGIN round's first-
                # contribution wall stamp rides the partial, so the
                # committer anchors its commit clock to the round's TRUE
                # fleet-wide birth instead of restarting a fresh full
                # deadline (the mechanism behind routine 2/4 commits).
                # Old receivers ignore the field (proto3 addition);
                # 0.0 = unknown, receiver falls back to its own clock.
                round_epoch=float(round_epoch or 0.0),
            )
            first = True
            for offset in range(0, len(blob), _CHUNK):
                piece = blob[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=head, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=head, payload=b"")

        for attempt in range(self.config.peer_retries):
            try:
                ack = self._peer_stub(target).ExchangePartial(
                    frames(), timeout=self.config.peer_timeout_s
                )
                if ack.accepted:
                    self._record("partials_shipped")
                    return
                logger.warning(
                    "peer rejected partial %s: %s", round_key, ack.error
                )
                self._record("partials_rejected")
                return
            except grpc.RpcError as exc:
                self._record("partial_ship_failures")
                logger.warning(
                    "partial ship attempt %d for %s failed: %s",
                    attempt + 1, round_key, exc.code(),
                )
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        logger.error("giving up shipping partial %s to %s", round_key, target)

    @_gen_gated
    def ExchangePartial(self, request_iterator, context):
        # Relay-only RPC (regional partial aggregates). Under a sealed relay
        # policy the caller must prove it is a relay in the signed relay set.
        if self._relay_caller_runtime() is not None:
            from . import relay_caller_auth as _rca

            _first, request_iterator = _rca.peek_first(request_iterator)
            enforced, caller, err = self._verify_relay_caller(context, "ExchangePartial", _first)
            if enforced and caller is None:
                return pb.PartialAck(accepted=False, error=f"relay_caller_auth:{err}")
        elif self._public_run_sealed():
            # A public run without a sealed relay policy: nothing can prove this caller is a
            # relay, and the lane these partials belong to (Contribute) is closed there.
            self._record("unauthenticated_lane_refused")
            self._record("unauthenticated_lane_refused:ExchangePartial")
            return pb.PartialAck(
                accepted=False,
                error="lane_closed:ExchangePartial is a relay's call and no relay policy is sealed on this public run")
        header = None
        chunks: list[bytes] = []
        received = 0
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is not None:
                    return pb.PartialAck(
                        accepted=False, error="stream carried two headers"
                    )
                header = frame.header
            if frame.payload:
                if header is None:
                    # Header-first, enforced: payload buffered before the
                    # header would bypass the per-lane admission caps below
                    # (the csrda cumulative bound only engages once the lane
                    # is known). Our own _ship_partial always leads with the
                    # header, so this only ever refuses a broken peer.
                    return pb.PartialAck(
                        accepted=False,
                        error="stream sent payload before its header",
                    )
                chunks.append(frame.payload)
                received += len(frame.payload)
                if (header.merge or "") == "csrda":
                    cap = 4 * self.config.csrda_max_contrib_bytes
                    declared = header.total_bytes or cap
                    if received > min(declared, cap):
                        self._record("csrda_oversize_refused")
                        return pb.PartialAck(
                            accepted=False, error="csrda_partial_oversize"
                        )
        if header is None or not header.is_partial:
            return pb.PartialAck(accepted=False, error="not a partial stream")
        blob = b"".join(chunks)
        # The chunk list holds a second full copy of the wire bytes; drop it
        # before any decode allocates on top of it.
        chunks.clear()
        if len(blob) != int(header.total_bytes):
            # Same truncation discipline as Contribute/_accept_mailbox, and
            # UNCONDITIONAL: a declared size of zero with a non-empty body
            # is exactly as wrong as a short stream. Every in-tree shipper
            # declares the true length (an empty partial declares 0 and
            # carries 0 bytes, which passes).
            return pb.PartialAck(
                accepted=False,
                round_key=header.round_key,
                error=(
                    f"truncated partial: got {len(blob)} bytes, header "
                    f"declared {header.total_bytes}"
                ),
            )
        merge_mode = header.merge or "mean"
        try:
            if merge_mode == "csrda":
                # 1-slot inbound decode bound (section 4): the semaphore
                # serializes the EXPANDED transient -- the decoded fp32
                # sums/masks, materialized exactly once and adopted by the
                # accumulator (never re-copied). ADMISSION runs inside the
                # slot too: on every refusal exit (retired, backpressure,
                # storeless, fenced, duplicate, conflict) the decoded
                # arrays die HERE, so no decoded partial ever outlives the
                # semaphore except one actually retained by a round.
                # Waiters hold only their bit-packed wire blob, which the
                # per-stream cumulative cap above already bounds.
                with self._csrda_partial_decode_semaphore:
                    decoded = csrda_wire.decode_partial(blob)
                    if int(decoded.topology_digest) != self._topology_digest:
                        # Free the expansion BEFORE the store/lock work and
                        # the return path -- refusals must not ride the
                        # frame out of the semaphore.
                        del decoded
                        blob = b""
                        self._record("csrda_topology_mismatch")
                        self._poison_csrda_round(
                            header.run_id, header.round_key,
                            "topology mismatch between relays",
                        )
                        # The poison row is durable; the LOCAL round must die
                        # with it, or its accumulator keeps folding (and
                        # deadline-committing into the store's refusal)
                        # under an identity the fleet was told is poisoned.
                        self._retire_local_round(
                            self._run(header.run_id), header.round_key
                        )
                        return pb.PartialAck(
                            accepted=False,
                            round_key=header.round_key,
                            error="csrda_topology_mismatch",
                        )
                    csrda_source = decoded.source_relay
                    # Sender allowlist: `source_relay` keys the partial map
                    # AND counts toward the R-1 completion test, so an
                    # unrecognized alias could both pin fragment-sized
                    # arrays per alias and complete a round early. Only the
                    # canonical backbone set (already digest-agreed) may
                    # ship partials, never ourselves, and only to the
                    # round's committer.
                    if (
                        csrda_source not in self.backbones
                        or csrda_source == self.backbone_self
                    ):
                        del decoded
                        blob = b""
                        self._record("csrda_partial_unknown_relay")
                        return pb.PartialAck(
                            accepted=False, round_key=header.round_key,
                            error="csrda_partial_unknown_relay",
                        )
                    if not self._is_committer(header.round_key):
                        del decoded
                        blob = b""
                        self._record("csrda_partial_wrong_committer")
                        return pb.PartialAck(
                            accepted=False, round_key=header.round_key,
                            error="csrda_partial_wrong_committer",
                        )
                    csrda_content_hash = int(decoded.content_hash)
                    partial = CsrdaAccumulator.from_partial(decoded)
                    # The accumulator ADOPTED the decoded arrays; drop the
                    # only other references to them (and the wire bytes)
                    # before admission, so a refusal frees everything
                    # inside the slot.
                    del decoded
                    blob = b""
                    ack, state, rnd = self._admit_partial(
                        header, merge_mode, partial, csrda_source,
                        csrda_content_hash, context,
                    )
                    del partial
            else:
                # v16 receiver-side dedupe: an identical partial for the
                # same round (lost-ack retry, sender-latch loss across a
                # round recreation, or any future re-ship bug) is dropped
                # idempotently BEFORE decode/adoption -- amplification
                # dies here whatever the sender does.
                digest = hashlib.blake2b(blob, digest_size=16).digest()
                dedupe_key = (header.run_id, header.round_key)
                if self._partial_digests.get(dedupe_key) == digest:
                    self._record("partial_duplicates_dropped")
                    return pb.PartialAck(
                        accepted=True, round_key=header.round_key
                    )
                self._partial_digests[dedupe_key] = digest
                while len(self._partial_digests) > 4096:
                    self._partial_digests.popitem(last=False)
                partial = (
                    SparseRDAAccumulator.from_partial_bytes(blob)
                    if merge_mode == "consensus_rda"
                    else (
                        GatherAccumulator.from_partial_bytes(blob)
                        if merge_mode in ("gather", "publish")
                        else Accumulator.from_partial_bytes(blob)
                    )
                )
                if not self._accumulator_has_content(partial):
                    # gen-15 chain, link 2 (receiver-side belt for peers
                    # predating the sender-side guard): a content-free
                    # partial can neither merge nor commit -- admitting one
                    # MINTS a zero-contributor round that spins the sweep's
                    # commit forever ("cannot gather an empty round") and,
                    # under a "-pr" key, blocks the leader's publish with a
                    # merge-mode conflict. Ack it (idempotent no-op: the
                    # sender's ship-once latch retires) and store nothing.
                    self._record("empty_partials_dropped")
                    return pb.PartialAck(
                        accepted=True, round_key=header.round_key
                    )
                ack, state, rnd = self._admit_partial(
                    header, merge_mode, partial, None, None, context,
                )
        except (MergeError, csrda_wire.CsrdaWireError) as exc:
            return pb.PartialAck(accepted=False, error=str(exc))
        if ack is not None:
            return ack
        # The commit runs OUTSIDE the decode slot: an inline merge can take
        # tens of seconds and must not starve partial ingress.
        self._record("partials_received")
        self._try_commit(state, rnd)
        return pb.PartialAck(accepted=True, round_key=header.round_key)

    def _admit_partial(
        self, header, merge_mode: str, partial, csrda_source,
        csrda_content_hash, context,
    ):
        """Round admission for ONE received partial: membership, creation,
        terminality guards, retry dedup, storage. Returns (ack, state, rnd);
        a non-None ack is final -- the partial was NOT newly stored and the
        caller must not attempt a commit. For csrda this runs INSIDE the
        decode semaphore so a refused partial is freed under its bound; the
        commit itself stays outside (it can take tens of seconds).
        """
        state = self._run(header.run_id)
        if csrda_source is None:
            # Relay-forwarded csrda partials omit composer identity
            # (header.composer_id defaults to 0) — touching would
            # spuriously keep composer 0 alive (Review re-review P1#6b).
            # Only client-originated contributions carry real identity.
            self._touch_member(state, header.composer_id)
        if csrda_source is not None:
            # Retry idempotence must survive ROUND EVICTION (section 4): a
            # committed round can leave RAM before the sender's lost-ack
            # retry lands, and the retained content-hash entry -- not the
            # round -- is what proves this exact partial was already
            # accepted. Consulted before any terminality NACK.
            existing = self._csrda_partial_hashes.get(
                (state.run_id, header.round_key, csrda_source)
            )
            if existing is not None and existing == csrda_content_hash:
                self._record("csrda_partial_retries")
                return (
                    pb.PartialAck(accepted=True, round_key=header.round_key),
                    state, None,
                )
        # Same split as _fold: state.lock for round-map membership only,
        # the round's own lock for its data.
        with state.lock:
            rnd = state.rounds.get(header.round_key)
            if rnd is None and self._round_is_retired(state, header.round_key):
                # Terminality (same guard as _fold): a peer's late partial
                # must not recreate a retired round either.
                return (
                    pb.PartialAck(
                        accepted=False,
                        round_key=header.round_key,
                        error="round already committed",
                    ),
                    state, None,
                )
            if rnd is None and merge_mode == "publish" and self.store is None:
                # Same fail-closed rule as ingress _fold: publish is only
                # sound with a durable linearization point, and a forwarded
                # partial must not create what a direct contribution could
                # not.
                self._record("publish_refused_storeless")
                return (
                    pb.PartialAck(
                        accepted=False, round_key=header.round_key,
                        error="publish requires a durable store",
                    ),
                    state, None,
                )
            if rnd is None and merge_mode == "csrda":
                open_csrda = sum(
                    1 for existing in state.rounds.values()
                    if existing.merge == "csrda"
                    and existing.committed is None and not existing.fenced
                )
                if open_csrda >= self.config.csrda_max_active:
                    self._record("csrda_backpressure")
                    return (
                        pb.PartialAck(
                            accepted=False, round_key=header.round_key,
                            error="csrda_backpressure",
                        ),
                        state, None,
                    )
                if self.store is None:
                    return (
                        pb.PartialAck(
                            accepted=False, round_key=header.round_key,
                            error="csrda_refused_storeless",
                        ),
                        state, None,
                    )
                empty = CsrdaAccumulator(
                    fragment_id=partial.fragment_id,
                    boundary_index=partial.boundary_index,
                    block_size=partial.block_size,
                    geometry_hash=partial.geometry_hash,
                    semantic_hash=partial.semantic_hash,
                    topology_digest=partial.topology_digest,
                    key_shapes=[(k.numel, k.lane) for k in partial.keys],
                )
                # Fix C: a partial-created committer round INHERITS the
                # ORIGIN round's epoch off the wire -- it gets only the
                # REMAINDER of the fleet-wide commit window, never a fresh
                # full restart (the restart was why cross-region partials
                # routinely arrived after the committer's clock expired ->
                # 2/4-contributor deadline commits). An unstamped partial
                # (old peer) falls back to arrival time, which is the old
                # behavior minus the 2x doubling.
                _partial_epoch = float(
                    getattr(header, "round_epoch", 0.0) or 0.0
                ) or time.time()
                _accept_s, _commit_s = self._lane_deadlines_s(
                    header.round_key, "csrda"
                )
                _accept_deadline, _commit_deadline = self._anchored_deadlines(
                    _partial_epoch, _accept_s, _commit_s
                )
                rnd = Round(
                    round_key=header.round_key,
                    numel=empty.numel,
                    dtype="opaque",
                    created_at=time.monotonic(),
                    accept_deadline=_accept_deadline,
                    epoch=_partial_epoch,
                    deadline=_commit_deadline,
                    local=empty,
                    merge="csrda",
                )
                state.rounds[header.round_key] = rnd
                self._evict_rounds(state)
            elif rnd is None:
                # Fix C: same epoch inheritance as the csrda arm above --
                # this replaces the v16 gdn2c "fresh committer deadline x2"
                # (see _lane_deadlines_s for why the doubling is retired).
                _partial_epoch = float(
                    getattr(header, "round_epoch", 0.0) or 0.0
                ) or time.time()
                _accept_s, _commit_s = self._lane_deadlines_s(
                    header.round_key, merge_mode
                )
                _accept_deadline, _commit_deadline = self._anchored_deadlines(
                    _partial_epoch, _accept_s, _commit_s
                )
                rnd = Round(
                    round_key=header.round_key,
                    numel=partial.numel,
                    dtype=header.dtype or "f32",
                    created_at=time.monotonic(),
                    accept_deadline=_accept_deadline,
                    epoch=_partial_epoch,
                    deadline=_commit_deadline,
                    local=(
                        SparseRDAAccumulator(
                            partial.numel,
                            max_amplification=partial.max_amplification,
                        )
                        if merge_mode == "consensus_rda"
                        else (
                            GatherAccumulator(partial.numel)
                            if merge_mode in ("gather", "publish")
                            else Accumulator.empty(partial.numel)
                        )
                    ),
                    merge=merge_mode,
                )
                state.rounds[header.round_key] = rnd
                self._evict_rounds(state)
        conflict = False
        with rnd.lock:
            if rnd.merge != merge_mode:
                # Same algebra guard as _fold. Without it a generic partial
                # under a csrda round key would be stored via context.peer()
                # -- bypassing the csrda allowlist, counting toward R-1
                # completion, and handing absorb() a foreign accumulator
                # class whose AttributeError would latch `committing`.
                return (
                    pb.PartialAck(
                        accepted=False,
                        round_key=header.round_key,
                        error=(
                            f"round {header.round_key} is {rnd.merge!r}, "
                            f"partial claims {merge_mode!r}"
                        ),
                    ),
                    state, None,
                )
            if rnd.committed is not None or rnd.committing or rnd.fenced:
                # Committed (or mid-merge with its snapshot already taken),
                # or FENCED: accept-and-ignore, matching the pre-split
                # behavior where a partial arriving after commit was
                # acknowledged but unused. The fenced arm matters for RAM:
                # fenced rounds stay mapped with their arrays released, and
                # storing a late partial into one would re-pin fragment-
                # sized arrays outside every cap, once per retry.
                # EXCEPT a same-relay DIFFERENT-hash resend: the frozen-
                # partial contract makes that a conflict even when the
                # round is terminal -- report it (no poison: the committed
                # bytes stay the promise) instead of falsely acking a
                # replacement as accepted.
                if csrda_source is not None:
                    known = rnd.partial_hashes.get(csrda_source)
                    if known is not None and known != csrda_content_hash:
                        self._record("csrda_partial_conflicts")
                        return (
                            pb.PartialAck(
                                accepted=False,
                                round_key=header.round_key,
                                error="csrda_partial_conflict",
                            ),
                            state, None,
                        )
                return (
                    pb.PartialAck(accepted=True, round_key=header.round_key),
                    state, None,
                )
            # Fix C: a partial for a LIVE local round min-updates the
            # common epoch (the origin may have opened the round before
            # our own region's first fold) -- the commit clock only ever
            # tightens toward the fleet-wide window, never restarts.
            self._adopt_round_epoch(
                rnd, float(getattr(header, "round_epoch", 0.0) or 0.0)
            )
            if csrda_source is not None:
                # STABLE relay identity (WSC_CSRDA_MERGE.md section 3.3):
                # `context.peer()` changes across reconnects, so a retried
                # partial would register as a second region. Key by the
                # sender's canonical endpoint; identical-content retry is
                # success, a conflicting replacement is refused, and overlap
                # between DISTINCT relays stays fatal at absorb. The ROUND-
                # LOCAL hash map is the authority (it survives both the
                # global FIFO's churn eviction and absorption into `local`);
                # the FIFO remains for retries that outlive the round.
                known = rnd.partial_hashes.get(csrda_source)
                if known is not None:
                    if known == csrda_content_hash:
                        self._record("csrda_partial_retries")
                        return (
                            pb.PartialAck(
                                accepted=True, round_key=header.round_key
                            ),
                            state, None,
                        )
                    # Terminal outcome. Latch the fence UNDER the detecting
                    # lock: without it a commit could set `committing` in
                    # the gap before the poison lands, win the store race,
                    # and publish a round the contract says must poison.
                    # (committing is False here -- the terminal arm above
                    # already returned otherwise -- and _try_commit rechecks
                    # `fenced` under this same lock before starting.) The
                    # poison/retire themselves need state.lock, which must
                    # never nest inside rnd.lock, so they stay below.
                    conflict = True
                    rnd.fenced = True
                else:
                    rnd.partial_hashes[csrda_source] = csrda_content_hash
                    self._csrda_partial_hashes[
                        (state.run_id, header.round_key, csrda_source)
                    ] = csrda_content_hash
                    while len(self._csrda_partial_hashes) > 4096:
                        self._csrda_partial_hashes.pop(
                            next(iter(self._csrda_partial_hashes))
                        )
                    rnd.peer_partials[csrda_source] = partial
            else:
                # Region name is carried implicitly: one partial per source
                # region.
                source = context.peer() if context else "peer"
                rnd.peer_partials[source] = partial
        if conflict:
            self._record("csrda_partial_conflicts")
            self._poison_csrda_round(
                state.run_id, header.round_key,
                f"partial conflict from {csrda_source}",
            )
            # A deterministic relay-to-relay conflict is terminal for the
            # LOCAL round as well (section 5.8): fence it and free its
            # arrays so it can neither fold nor deadline-commit under an
            # identity the fleet has been told is poisoned.
            self._retire_local_round(state, header.round_key)
            return (
                pb.PartialAck(
                    accepted=False,
                    round_key=header.round_key,
                    error="csrda_partial_conflict",
                ),
                state, None,
            )
        return (None, state, rnd)

    def _retire_key(self, state: RunState, round_key: str) -> None:
        with state.lock:
            state.retired_round_keys[round_key] = True
            while len(state.retired_round_keys) > 65536:
                state.retired_round_keys.popitem(last=False)

    def _retire_local_round(self, state: RunState, round_key: str) -> None:
        """Drop a round from RAM once a TERMINAL outcome exists durably
        (committed result pulled or loaded, remote expired/poison marker,
        poison, fence). The local accumulator can never legally commit past
        that point, so keeping it pins fragment-sized arrays for nothing.

        The release runs under the round's OWN lock with `fenced` set first,
        so a concurrent fold observes terminality instead of mutating freed
        arrays. A mid-merge commit (`committing`) keeps its arrays -- the
        merge thread reads them OUTSIDE the lock and loses at the store's
        linearization point instead, exactly like the _pull_committed path
        -- and the round then STAYS MAPPED (fenced) until the sweeper: an
        unmapped-but-resident round would be invisible to the Health
        residency gauge for the whole merge.
        """
        with state.lock:
            rnd = state.rounds.get(round_key)
            state.retired_round_keys[round_key] = True
            while len(state.retired_round_keys) > 65536:
                state.retired_round_keys.popitem(last=False)
        if rnd is None:
            return
        released = False
        with rnd.lock:
            rnd.fenced = True
            if not rnd.committing:
                if rnd.merge == "csrda":
                    rnd.local.release_arrays()
                else:
                    rnd.local.release_payloads()
                rnd.peer_partials.clear()
                released = True
        if released:
            with state.lock:
                if state.rounds.get(round_key) is rnd:
                    state.rounds.pop(round_key, None)

    def _round_is_retired(self, state: RunState, round_key: str) -> bool:
        """Terminality check for a key with no in-memory round.

        Memory first, then the durable store: a committed or fenced row that
        survived a restart is just as terminal as one still in RAM. Called
        with state.lock held (dict lookup only); the store consult is its
        own short lock and only runs on the rnd-None slow path.
        """
        if round_key in state.retired_round_keys:
            return True
        if self.store is not None:
            return (
                self.store.round_status(
                    run_id=state.run_id, round_key=round_key
                )
                is not None
            )
        return False

    def _live_commit_grace_s(self, rnd) -> float:
        """Live-node grace at deadline: GRACE for csrda, SHORT for tree planes.

        The long grace ("never-seen nodes keep the full grace (startup)")
        protects a csrda fragment whose live contributor has not shown up
        on the lane yet. On the tight tree planes it is poison after a
        relay restart: `lane_last_boundary` is empty, so EVERY missing
        owner is "unseen" and every partial router/qb round parks for the
        full GRACE (330 s) on top of PLANE_DEADLINE_S -- 51f5 04:57Z:
        "round router-... waiting for live nodes +330s missing=[0,1,3,4,
        5,6,7,8,9]", zero router commits in 10 min, box queues pinned at
        cap 64. A partial mean round must resolve in SHORT so the boxes'
        single in-flight slots free, phase-lock on the next round, and
        the backlog drains. `MESH_BACKBONE_LIVE_COMMIT_GRACE_ALL_LANES=1`
        restores the old global behaviour.
        """
        grace = float(
            os.environ.get("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180") or 180
        ) * self._cadence_factor()
        if str(getattr(rnd, "merge", "")) == "csrda":
            return grace
        if os.environ.get(
            "MESH_BACKBONE_LIVE_COMMIT_GRACE_ALL_LANES", "0"
        ) == "1":
            return grace
        short = float(
            os.environ.get("MESH_BACKBONE_LIVE_COMMIT_SHORT_S", "20") or 20
        )
        return min(grace, short)

    def _cadence_factor(self) -> float:
        """The measured-period scale of the relay's seconds constants (>= 1;
        1.0 when unfed or disabled). Logged on every applied change."""
        cadence = getattr(self, "cadence", None)
        if cadence is None:
            return 1.0
        factor = float(cadence.poke())
        if abs(factor - self._cadence_logged) > 1e-9:
            snap = cadence.snapshot()
            logger.warning(
                "cadence_factor %.3f -> %.3f (fleet p50 step_s=%s, reporting=%d, excused=%s)",
                self._cadence_logged, factor, snap.get("fleet_p50_step_s"),
                int(snap.get("reporting", 0)), snap.get("excused"),
            )
            self._cadence_logged = factor
        return factor

    @staticmethod
    def _live_commit_extend_s(rnd) -> float:
        """The live-commit EXTEND clock, scoped to the trunk (csrda) lane.

        The extension exists for csrda: a fragment whose live contributor
        is one relay stall away must not be committed without it (51f0/51f1
        held-offer work). The tight TREE planes (router at cadence 6 steps,
        qb_targets, norms_residual, msa_indexer) are the opposite case:
        each box keeps ONE round in flight per plane and queues the rest,
        so a partial round that lingers for SHORT+EXTEND (150 s) holds
        every box's slot longer than the plane's cadence, the queues hit
        their cap, boxes pop and submit DIFFERENT stale rounds, and every
        round from then on is partial -- a metastable dead plane. Measured
        51f5 2026-09-04: router rounds 10/10 through 00:59, then 4.0 /
        3.5 / 2.6 / 2.0 contributors per hour, 5 commits/h against a
        65/h cadence, box queues pinned at cap 64. With EXTEND=0 those
        rounds resolve in SHORT (30 s) and the backlog drains.
        MESH_BACKBONE_LIVE_COMMIT_EXTEND_ALL_LANES=1 restores the old
        global behaviour.
        """
        raw = float(
            os.environ.get("MESH_BACKBONE_LIVE_COMMIT_EXTEND_S", "0") or 0.0
        )
        if raw <= 0.0:
            return 0.0
        if str(getattr(rnd, "merge", "")) == "csrda":
            return raw
        if os.environ.get(
            "MESH_BACKBONE_LIVE_COMMIT_EXTEND_ALL_LANES", "0"
        ) == "1":
            return raw
        return 0.0

    def _fence_round(self, header) -> "pb.ContributeAck":
        """Atomic fence-vs-commit arbitration for one round key.

        Deadlines CHAIN across relays (receipt deadline -> forward at local
        deadline -> fresh committer deadline), so no client-side horizon
        arithmetic can be authoritative. This op is: exactly one relay -- the
        round's committer -- decides, and the decision is a WRITE, not a
        guess. Answer `committed=True`: the result exists (or is being
        committed right now); fetch and apply it. Answer `committed=False`:
        a tombstone now blocks any future commit of this key, everywhere and
        across restarts.
        """
        state = self._run(header.run_id)
        self._touch_member(state, header.composer_id)
        key = header.round_key
        # csrda fences carry the client topology authority in `kind`
        # ("csrda_topo:<hex>"): a drifted relay must refuse to arbitrate
        # rather than route the fence to a wrong committer and write a
        # false tombstone (§3.3).
        if key.startswith("csrda"):
            claimed = -1
            if str(header.kind).startswith("csrda_topo:"):
                try:
                    claimed = int(str(header.kind).split(":", 1)[1], 16)
                except ValueError:
                    claimed = -1
            if claimed != self._topology_digest:
                self._record("csrda_topology_mismatch")
                return pb.ContributeAck(
                    round_key=key, error="csrda_topology_mismatch: fence"
                )
        committer = self.committer_for(key)
        if len(self.backbones) > 1 and not self._is_committer(key):
            # Forward: exactly one authority arbitrates. Dest-split
            # plane homes never take this path (_is_committer is True).
            try:
                ack = self._peer_stub(committer).Contribute(
                    iter(
                        [
                            pb.Frame(
                                header=pb.Header(
                                    run_id=header.run_id,
                                    round_key=key,
                                    composer_id=header.composer_id,
                                    node_id=header.node_id,
                                    merge="fence",
                                    kind=header.kind,
                                )
                            )
                        ]
                    ),
                    timeout=self.config.peer_timeout_s,
                )
            except grpc.RpcError as exc:
                self._record("fence_forward_failures")
                return pb.ContributeAck(
                    round_key=key,
                    error=f"fence forward failed: {exc.code()}",
                )
            if ack.error:
                return ack
            if int(getattr(ack, "inclusion", 0) or 0) == 4:
                # FENCE_WAIT from the authority: the round is LIVE there.
                # Propagate untouched -- mirroring a tombstone here is the
                # exact skip-while-committer-commits fork (code-review r1,
                # Review #1).
                self._record("fence_forward_waits")
                return ack
            if ack.committed:
                # Make the winner locally fetchable: ensure a shell round
                # exists so FetchResult's committer pull path engages.
                # csrda keys need none -- their fetch path pulls without a
                # shell and persists durably.
                with state.lock:
                    if key not in state.rounds and not key.startswith("csrda"):
                        state.rounds[key] = Round(
                            round_key=key,
                            numel=0,
                            dtype="f32",
                            created_at=time.monotonic(),
                            deadline=time.monotonic()
                            + self.config.round_deadline_s,
                            local=GatherAccumulator(0),
                            merge="gather",
                            # CACHE SHELL, never a contributor: pre-arm the
                            # ship-once latch so the sweep can never forward
                            # this empty accumulator as a partial (gen-15:
                            # empty gather partials under "-pr" keys minted
                            # uncommittable zero-contributor rounds on the
                            # committer -- belt to _maybe_ship_partial's
                            # content guard).
                            partial_shipped=True,
                        )
            else:
                # Mirror the tombstone locally so our own guards refuse
                # late contributions without a peer hop. The pop + release
                # runs under the round's own lock (fenced set first) so a
                # concurrent fold can never mutate freed arrays.
                self._retire_local_round(state, key)
                if self.store is not None:
                    self.store.put_tombstone(
                        run_id=state.run_id, round_key=key,
                        fenced_at=time.time(),
                    )
            return ack
        # Local authority (committer, or single-relay deployment). The
        # arbitration is only sound with a durable store: the rounds-table
        # row is the linearization point, and without it a contribution
        # racing the fence can create a fresh Round and deadline-commit a
        # result "fenced" peers already classified as missed. Production
        # relays always run with a store (deploy_backbone.sh); refuse
        # loudly rather than arbitrate approximately.
        if self.store is None:
            self._record("fences_refused_storeless")
            return pb.ContributeAck(
                round_key=key,
                error=(
                    "fence requires a durable store; this relay is "
                    "storeless (set MESH_BACKBONE_STORE)"
                ),
            )
        with state.lock:
            rnd = state.rounds.get(key)
        if rnd is not None and rnd.fenced:
            # Already terminated locally (quorum sweep, ref-disagree, ...):
            # the tombstone holds; agree via the store arbitration below --
            # never FENCE_WAIT on a round that is already dead.
            rnd = None
        if rnd is not None:
            with rnd.lock:
                if rnd.committed is not None:
                    return pb.ContributeAck(
                        round_key=key,
                        committed=True,
                        contributors=rnd.committed_contributors,
                    )
                # TRUNK_LANE_REDESIGN v7 §2.5 (FENCE_WAIT): a fence must
                # never destroy a LIVE round still inside its deadline
                # ENVELOPE -- the ae66 death was laggards mass-fencing
                # rounds their peers were about to commit. The envelope
                # includes grace headroom even before _try_commit lazily
                # installs it (code-review r1, Review #2: the
                # post-deadline/pre-sweeper tombstone window), and a
                # COMMITTING round is always WAIT (its merge wins or
                # fails on its own).
                _now = time.monotonic()
                _live_until = float(
                    getattr(rnd, "live_grace_until", 0.0) or 0.0
                )
                _deadline = max(float(rnd.deadline), _live_until)
                if _live_until <= 0.0:
                    _deadline += float(
                        os.environ.get(
                            "MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180"
                        )
                        or 180.0
                    ) * self._cadence_factor() + self._live_commit_extend_s(rnd)
                if rnd.committing or _now < _deadline:
                    self._record("fences_deferred_open_round")
                    # inclusion=4 is FENCE_WAIT (backbone.proto comment):
                    # non-fatal, not a tombstone; retry after the round's
                    # own envelope.
                    return pb.ContributeAck(
                        round_key=key,
                        committed=False,
                        inclusion=4,
                    )
                has_content = self._accumulator_has_content(
                    rnd.local
                ) or any(
                    self._accumulator_has_content(partial)
                    for partial in rnd.peer_partials.values()
                )
                if not has_content and not rnd.committing:
                    rnd.fenced = True
                    if rnd.merge == "csrda":
                        rnd.local.release_arrays()
                    else:
                        rnd.local.release_payloads()
                    rnd.peer_partials.clear()
            if has_content:
                # Past the envelope WITH content: the sweep disposition
                # is COMMIT (k>=1 commits), never a fence (Review r1 #3).
                # Try it now; on success answer committed.
                #
                # OUTSIDE rnd.lock, exactly like the sweeper: _try_commit
                # takes rnd.lock itself and Round.lock is a plain
                # non-reentrant Lock. Calling it from inside the lock
                # self-deadlocked this handler and left the round locked
                # forever (51f5 relay_d 2026-09-04: five rounds wedged, 926
                # Health handlers queued on their locks, the 1024-thread
                # pool exhausted, every trunk RPC starved, fleet trunk
                # stalled at boundary 89 with no log line anywhere).
                committed_now = False
                try:
                    committed_now = bool(self._try_commit(state, rnd))
                except Exception:  # noqa: BLE001 - fall through to wait
                    committed_now = False
                with rnd.lock:
                    if committed_now and rnd.committed is not None:
                        return pb.ContributeAck(
                            round_key=key,
                            committed=True,
                            contributors=rnd.committed_contributors,
                        )
                self._record("fences_deferred_content_round")
                return pb.ContributeAck(
                    round_key=key,
                    committed=False,
                    inclusion=4,
                )
            if rnd.committing and rnd.committed is None:
                # A merge snapshot is in flight; it wins or fails on its
                # own -- wait it out rather than racing its publication.
                rnd.ready.wait(timeout=float(self.config.peer_timeout_s))
                with rnd.lock:
                    if rnd.committed is not None:
                        return pb.ContributeAck(
                            round_key=key,
                            committed=True,
                            contributors=rnd.committed_contributors,
                        )
                    rnd.fenced = True
        # The rounds table is the linearization point: a concurrent or
        # crash-recovered commit that persisted first wins here.
        # Reaching here requires NO content anywhere (live rounds answered
        # FENCE_WAIT above; content rounds tried commit): the terminal
        # reason is "empty" — a safe skip at every client.
        fence_won = self.store.put_tombstone(
            run_id=state.run_id, round_key=key, fenced_at=time.time(),
            reason="empty",
        )
        if not fence_won:
            self._record("fences_lost_to_commit")
            return pb.ContributeAck(round_key=key, committed=True)
        self._retire_key(state, key)
        # Belt-and-braces for the in-memory race: a contribution that
        # slipped in between our round lookup and the tombstone write
        # created a Round that is already doomed (its put_round will read
        # the tombstone and abort) -- mark it fenced so its sweeper commit
        # attempt short-circuits and its late contributions are refused.
        with state.lock:
            raced = state.rounds.get(key)
        if raced is not None:
            with raced.lock:
                raced.fenced = True
                # `committing` guard, same as every other terminal release:
                # the bounded ready.wait above can time out UNDER a long
                # merge, which reads these arrays outside the lock. The
                # losing merge releases them itself when its put_round hits
                # the tombstone.
                if not raced.committing:
                    if raced.merge == "csrda":
                        raced.local.release_arrays()
                    else:
                        # Generic rounds too (gather/publish/mean): a
                        # payload folded into this doomed shell between the
                        # round lookup and the tombstone CAS would
                        # otherwise pin its bytes until stale eviction --
                        # for a publish payload, a full reduced consensus
                        # held ~an hour for nothing.
                        raced.local.release_payloads()
                    raced.peer_partials.clear()
        self._record("rounds_fenced")
        return pb.ContributeAck(round_key=key, committed=False)

    def _try_commit(self, state: RunState, rnd: Round) -> bool:
        """Commit when every region has reported, or the deadline has passed.

        The merge itself runs OUTSIDE every lock. It is the single most
        expensive thing this server does -- an outer-lane gather is hundreds
        of MB of numpy per fragment -- and it used to run under the run-wide
        lock, which meant one fat round froze Poll (the supervisor heartbeat
        path), Deliver, Health, and every other round on both backbones at
        once. The readiness checks below tolerate benign races: a check that
        misses the newest arrival simply declines to commit on THIS call, and
        the next Contribute/FetchResult poll retries. The one transition that
        must be exact -- exactly one thread commits -- is guarded by
        `committing` under the round's own lock.
        """
        if not self._is_committer(rnd.round_key) and len(self.backbones) > 1:
            return False
        if rnd.committed is not None or rnd.fenced:
            return False
        # Dest-split: every box Contributes to this home. The 3-home
        # digest set still lists --peer, but those peers never see the
        # contribute, so the hashed-committer partial quorum made
        # have_all impossible (ae31 3/4, ae32 no apply + fence UNKNOWN).
        have_all = (
            self._region_complete(state, rnd)
            and len(rnd.peer_partials) + len(rnd.absorbed_partials) >= len(
                [b for b in self.backbones if b != self.backbone_self]
            )
        ) if len(self.backbones) > 1 and not self._dest_split_home() else self._region_complete(state, rnd)
        if rnd.merge == "publish":
            # Single-writer commit-once publish: complete the moment ANY
            # contribution exists (local fold or a forwarded partial) --
            # there is exactly one legal writer, and its readers are
            # parked on FetchResult.
            have_all = rnd.local.weight > 0.0 or bool(rnd.peer_partials)
        now = time.monotonic()
        expired = now >= rnd.deadline
        if self._manifest_owners(rnd.round_key):
            have_all = self._manifest_complete(state, rnd)
            if not have_all:
                if expired:
                    # Fail closed at the startup bound. Never publish a subset,
                    # lengthen live-round grace, or manufacture a retry namespace.
                    with rnd.lock:
                        if rnd.committing or rnd.committed is not None:
                            return False
                        rnd.fenced = True
                        rnd.ready.set()
                    if self.store is not None:
                        self.store.put_tombstone(run_id=state.run_id,
                            round_key=rnd.round_key, fenced_at=time.time())
                    self._retire_key(state, rnd.round_key)
                    self._record("manifest_incomplete_expired")
                return False
        if have_all:
            pass
        elif expired:
            missing_live = self._missing_live_contributor_nodes(state, rnd)
            grace = self._live_commit_grace_s(rnd)
            n_here = int(getattr(rnd.local, "n_contrib", 0) or 0)
            if n_here == 0:
                boxes = getattr(rnd.local, "contributor_boxes", None)
                n_here = len(boxes) if boxes else 0
            if n_here == 0:
                # Mean/gather accumulators carry local content as
                # weight/contributors, not n_contrib (code-review r1,
                # Review #2): a locally-contributed mean round at deadline
                # is NOT empty and must take the grace.
                _contrib = getattr(rnd.local, "contributors", None)
                if hasattr(_contrib, "__len__"):
                    # mean/gather accumulators keep a contributor SET
                    n_here = len(_contrib)
                else:
                    n_here = int(_contrib or 0)
                if n_here == 0 and float(
                    getattr(rnd.local, "weight", 0.0) or 0.0
                ) > 0.0:
                    n_here = 1
            if n_here == 0:
                n_here = sum(
                    int(getattr(partial, "n_contrib", 0) or 0)
                    or len(getattr(partial, "contributor_boxes", None) or ())
                    or len(getattr(partial, "contributors", None) or ())
                    for partial in rnd.peer_partials.values()
                    if self._accumulator_has_content(partial)
                )
            if n_here == 0:
                # Empty at deadline: do NOT start a live-node grace.
                # Fetch-ahead used to mint an empty round, wait +180s for
                # missing=[0,1,2,3], and park every worker (ae17).
                # Empty peer-partial shells (gen-15 cache echoes) count
                # as nothing — same as no partials.
                # Fall through to the empty-tombstone path below.
                missing_live = []
            if missing_live and grace > 0.0:
                # Active-but-late (seen on this lane within LAG) get a
                # short wait: their contribute 502'd, sitting 180+180s
                # just makes the next head worse (aa31 B missing).
                # Never-seen nodes keep the full grace (startup).
                family = lane_family(rnd.round_key)
                with state.lock:
                    last = {
                        node: bound
                        for (fam, node), bound in state.lane_last_boundary.items()
                        if fam == family
                    }
                unseen = [n for n in missing_live if last.get(n) is None]
                if not unseen:
                    grace = float(
                        os.environ.get(
                            "MESH_BACKBONE_LIVE_COMMIT_SHORT_S", "20"
                        )
                        or 20
                    )
                if not rnd.live_grace_used:
                    rnd.live_grace_used = True
                    rnd.live_grace_until = now + grace
                    rnd.deadline = rnd.live_grace_until
                    logger.info(
                        "round %s waiting for live nodes +%.0fs missing=%s",
                        rnd.round_key,
                        grace,
                        missing_live,
                    )
                    return False
                if now < rnd.live_grace_until:
                    return False
                extend = self._live_commit_extend_s(rnd)
                # v7 §8: the extension applies to ALL missing live nodes
                # within LIVE_LANE_LAG (the wait set already excludes
                # genuine trailers) -- restricting it to never-seen nodes
                # meant seen-before laggards got only the short grace and
                # every skewed round deadline-committed partial (ae66:
                # 75-83% of rounds < 4/4).
                if missing_live and extend > 0.0 and not rnd.live_grace_extended:
                    rnd.live_grace_extended = True
                    rnd.live_grace_until = now + extend
                    rnd.deadline = rnd.live_grace_until
                    logger.info(
                        "round %s extending live wait +%.0fs missing=%s",
                        rnd.round_key,
                        extend,
                        missing_live,
                    )
                    return False
        else:
            return False
        empty_terminal = False
        with rnd.lock:
            if rnd.committed is not None or rnd.committing or rnd.fenced:
                return False
            # Content across local AND partials -- an empty peer partial
            # (cache-shell echo, old-peer wire) counts as NOTHING: it can
            # neither merge nor commit. The old `weight <= 0 and no
            # partials` guard let a round holding ONLY empty partials pass
            # into the merge, where "cannot gather an empty round" then
            # failed EVERY sweep retry forever -- a bare-expiry round that
            # never reached a client-consumable terminal state (gen-15
            # gridlock: box-A's recovery heads waited on exactly such "-pr"
            # keys).
            if not (
                self._accumulator_has_content(rnd.local)
                or any(
                    self._accumulator_has_content(partial)
                    for partial in rnd.peer_partials.values()
                )
            ):
                if not expired:
                    return False
                # Fix C terminality contract: at the commit deadline EVERY
                # open round resolves -- commit with whoever contributed,
                # or a durable TOMBSTONE clients consume as a definitive
                # miss through the existing fence arbitration. Never a
                # bare expiry. Fenced under this lock so a racing fold
                # observes terminality before the release below.
                rnd.fenced = True
                if rnd.merge == "csrda":
                    rnd.local.release_arrays()
                else:
                    rnd.local.release_payloads()
                rnd.peer_partials.clear()
                empty_terminal = True
            else:
                # From here on the round is frozen: late folds are refused,
                # so the snapshot below is stable while the merge runs
                # unlocked.
                rnd.committing = True
                partials = dict(rnd.peer_partials)
        if empty_terminal:
            self._record("rounds_tombstoned_empty")
            logger.warning(
                "round %s reached its commit deadline with zero contributor "
                "content; tombstoning (terminal, client-consumable) instead "
                "of leaving a bare expiry",
                rnd.round_key,
            )
            if self.store is not None:
                try:
                    self.store.put_tombstone(
                        run_id=state.run_id, round_key=rnd.round_key,
                        fenced_at=time.time(), reason="empty",
                    )
                except Exception:  # noqa: BLE001
                    # In-memory fence/retire below still terminates the
                    # round locally; a later client fence retries the
                    # durable write itself.
                    logger.exception(
                        "empty-round tombstone persistence failed for %s",
                        rnd.round_key,
                    )
            self._retire_local_round(state, rnd.round_key)
            rnd.ready.set()
            return False
        try:
            if rnd.merge == "csrda":
                # Canonical absorption order: sorted stable relay id
                # (section 3.3). Late folds are frozen by `committing`, so
                # mutating the local accumulator directly is safe and avoids
                # a second fragment-sized allocation. A deterministic
                # relay-to-relay conflict here (semantic/geometry/overlap)
                # POISONS the round durably: clients must see a typed fatal,
                # never an endless fence-and-continue (§5.8).
                try:
                    for _relay_key in sorted(partials):
                        rnd.local.absorb(partials[_relay_key])
                except MergeError as exc:
                    self._poison_csrda_round(
                        state.run_id, rnd.round_key, str(exc)
                    )
                    with rnd.lock:
                        rnd.fenced = True
                        rnd.committing = False
                        rnd.local.release_arrays()
                        rnd.peer_partials.clear()
                    self._retire_key(state, rnd.round_key)
                    return False
                if partials:
                    # The absorbed partials now live in rnd.local (identity
                    # sets included). Drop the round's own references so a
                    # persist-failure retry cannot absorb them a SECOND
                    # time -- the re-absorb saw its own composers as
                    # overlap and poisoned a perfectly good round. Late
                    # re-sends of the same partials are absorbed by the
                    # content-hash retry ack, never re-stored. The relay
                    # ids move to `absorbed_partials` so the completion
                    # test still counts them on that retry.
                    with rnd.lock:
                        for _relay_key in partials:
                            rnd.peer_partials.pop(_relay_key, None)
                        rnd.absorbed_partials.update(partials)
                quorum = self._csrda_quorum(state)
                _expected_boxes = self._csrda_expected_boxes(state)
                if (
                    hasattr(rnd.local, "same_seq_ref_cohort_ok")
                    and not rnd.local.same_seq_ref_cohort_ok(
                        # Empty expected set => vacuous OK (no authority to
                        # arbitrate; the quorum gate above already blocks
                        # commits) — never fall back to the unfiltered
                        # cohort where learners alone could tombstone.
                        boxes=_expected_boxes
                    )
                ):
                    # Same applied_seq, disagreeing ref hashes: committing
                    # would publish a mixed merge and latch every client
                    # (ae16 csrda_ref_hash_fork). Tombstone so the skip is
                    # fleet-uniform; EF holds the residual.
                    self._record("csrda_rounds_tombstoned_ref_disagree")
                    logger.warning(
                        "csrda round %s tombstoned: same-seq ref_hash "
                        "disagreement across %d boxes",
                        rnd.round_key, len(rnd.local.contributor_boxes),
                    )
                    fence_held = self.store.put_tombstone(
                        run_id=state.run_id, round_key=rnd.round_key,
                        fenced_at=time.time(), reason="ref_disagreement",
                    )
                    with rnd.lock:
                        rnd.fenced = True
                        rnd.committing = False
                        rnd.local.release_arrays()
                        rnd.peer_partials.clear()
                    self._retire_key(state, rnd.round_key)
                    if not fence_held:
                        self._record("csrda_ref_disagree_tombstones_lost")
                    return False
                # FAIL CLOSED on an empty expected set (Review confirm
                # #3): no live registered owner means NOTHING may commit —
                # the raw-count fallback let two ahead weight-0 learners
                # satisfy quorum at expiry and hand late owners a commit
                # instead of conservation. Rounds hold to expiry-tombstone
                # until owners (re-)register.
                _owner_contrib = len(
                    {
                        int(b)
                        for b in getattr(
                            rnd.local, "contributor_boxes", ()
                        )
                    }
                    & _expected_boxes
                )
                if _owner_contrib < quorum:
                    # Sub-quorum at deadline: TOMBSTONE, never a private
                    # low-quorum commit -- one durable truth either way
                    # (section 2.2). Only reachable on expiry: region
                    # completion implies the full roster contributed.
                    self._record("csrda_rounds_tombstoned_quorum")
                    fence_held = self.store.put_tombstone(
                        run_id=state.run_id, round_key=rnd.round_key,
                        fenced_at=time.time(),
                    )
                    with rnd.lock:
                        rnd.fenced = True
                        rnd.committing = False
                        # terminal outcome: free the arrays NOW (§4) — a
                        # persistently sub-quorum run must not accumulate
                        # fragment buffers toward the generic retention cap.
                        rnd.local.release_arrays()
                        rnd.peer_partials.clear()
                    self._retire_key(state, rnd.round_key)
                    if not fence_held:
                        # A concurrent commit (crash-recovered) beat the
                        # tombstone: the stored bytes are the promise.
                        self._record("csrda_quorum_tombstones_lost")
                    return False
                wire = rnd.local.to_result_bytes(
                    result_dtype=self._csrda_result_dtype_code()
                )
                merged = rnd.local
            elif rnd.merge in ("gather", "publish"):
                combined = GatherAccumulator(rnd.numel)
                combined.absorb(rnd.local)
                poison_publish = False
                for _key, partial in sorted(partials.items()):
                    if rnd.merge == "publish":
                        overlap = (
                            combined.contributors & partial.contributors
                        )
                        if overlap:
                            # Same composer via two relays: a byte-
                            # identical echo (regional retry) dedupes; a
                            # CONFLICT poisons below. Either way absorb()
                            # must not run -- its overlap error would
                            # strand the round in a sweeper retry loop
                            # forever instead of reaching the poison.
                            identical = all(
                                combined.packets[c].tobytes()
                                == partial.packets[c].tobytes()
                                for c in overlap
                            )
                            if identical:
                                continue
                            poison_publish = True
                            break
                        try:
                            combined.absorb(partial)
                        except MergeError:
                            # Geometry conflict (mismatched numel across
                            # writers): every retry fails identically, so
                            # the generic commit-error path would wedge
                            # the sweeper forever. Conflicting writers on
                            # a commit-once key are terminal -- poison.
                            poison_publish = True
                            break
                        continue
                    combined.absorb(partial)
                if (
                    rnd.merge == "gather"
                    and not have_all
                    and lane_family(rnd.round_key) == "gdn2c"
                ):
                    quorum_frac = float(
                        os.environ.get(
                            "MESH_BACKBONE_GDN2C_QUORUM_FRAC", "0"
                        )
                        or 0.0
                    )
                    quorum_floor = int(
                        os.environ.get(
                            "MESH_BACKBONE_GDN2C_QUORUM_MIN", "0"
                        )
                        or 0
                    )
                    # Quorum is MEMBERSHIP-RELATIVE, counted in NODES
                    # (one leader contribution per node on this lane):
                    # live = arrived nodes + live-but-late nodes under
                    # the LAG rule, so a dead box ages out of the
                    # denominator instead of freezing the lane forever
                    # (a fixed 3-of-4 would have frozen the decay core
                    # the moment two boxes died -- reviewer finding,
                    # 2026-08-17). A 1-node remnant trains alone: with
                    # one committer home and commit-once rounds there
                    # is nothing it can fork from.
                    arrived_nodes: set = set()
                    unknown_contribs = 0
                    with state.lock:
                        for c in combined.contributors:
                            member = state.members.get(c)
                            if member is not None:
                                arrived_nodes.add(member.node_id)
                            else:
                                # Contributor with no membership row
                                # (races, restarts): count it as a
                                # DISTINCT arrived node rather than
                                # dropping it -- dropping shrinks the
                                # arrived set and can tombstone a round
                                # that had the bodies (reviewer 2 hole).
                                # Conservative toward committing.
                                unknown_contribs += 1
                    missing_live = self._missing_live_contributor_nodes(
                        state, rnd
                    )
                    arrived_count = len(arrived_nodes) + unknown_contribs
                    live_nodes = (
                        len(arrived_nodes | set(missing_live))
                        + unknown_contribs
                    )
                    required = 0
                    if quorum_frac > 0.0:
                        required = int(
                            math.ceil(quorum_frac * max(1, live_nodes))
                        )
                    required = max(required, quorum_floor)
                    if required > 0 and arrived_count < required:
                        # Deadline-quorum contract (GDN2_SYNC_REDESIGN
                        # §3.1): a sub-quorum gather at the commit
                        # deadline TOMBSTONES -- one durable "skipped"
                        # verdict every consumer resolves identically
                        # (window re-offered via EF fleet-wide) --
                        # instead of committing a small-subset mean
                        # that would steer the shared trajectory. Same
                        # shape as the csrda sub-quorum tombstone above.
                        self._record("gdn2c_rounds_tombstoned_quorum")
                        logger.warning(
                            "gdn2c round %s expired with %d/%d node "
                            "quorum (live=%d, frac=%.2f, floor=%d); "
                            "tombstoning (uniform skip)",
                            rnd.round_key,
                            arrived_count,
                            required,
                            live_nodes,
                            quorum_frac,
                            quorum_floor,
                        )
                        fence_held = True
                        if self.store is not None:
                            try:
                                fence_held = self.store.put_tombstone(
                                    run_id=state.run_id,
                                    round_key=rnd.round_key,
                                    fenced_at=time.time(),
                                )
                            except Exception:  # noqa: BLE001
                                logger.exception(
                                    "gdn2c quorum tombstone persistence "
                                    "failed for %s",
                                    rnd.round_key,
                                )
                        with rnd.lock:
                            rnd.fenced = True
                            rnd.committing = False
                            rnd.local.release_payloads()
                            rnd.peer_partials.clear()
                        self._retire_key(state, rnd.round_key)
                        rnd.ready.set()
                        if not fence_held:
                            self._record("gdn2c_quorum_tombstones_lost")
                        return False
                if rnd.merge == "publish" and (
                    poison_publish or len(combined.contributors) > 1
                ):
                    # Two writers reached one publish key across relays
                    # (the per-relay single-writer guard cannot see peers).
                    # Committing a concatenation would serve bytes neither
                    # writer built; picking one silently would let two
                    # incarnations believe different truths. POISON the key
                    # -- durable tombstone, terminal -- so every reader
                    # resolves the round unreduced via the fence path.
                    logger.error(
                        "publish round %s has conflicting writers "
                        "(%d contributors, same-composer conflict=%s); "
                        "tombstoning",
                        rnd.round_key, len(combined.contributors),
                        poison_publish,
                    )
                    self._record("publish_multi_writer_poisoned")
                    if self.store is not None:
                        try:
                            self.store.put_tombstone(
                                run_id=state.run_id,
                                round_key=rnd.round_key,
                                fenced_at=time.time(),
                            )
                        except Exception:  # noqa: BLE001
                            # The tombstone must be durable BEFORE the
                            # round turns terminal; on failure release the
                            # commit latch and let the sweeper retry --
                            # never leave `committing` latched (that
                            # defeats fences and eviction).
                            logger.exception(
                                "publish poison persistence failed for %s",
                                rnd.round_key,
                            )
                            with rnd.lock:
                                rnd.committing = False
                            return False
                    with rnd.lock:
                        rnd.fenced = True
                        rnd.committing = False
                    # Fully retire (ledger + release + UNMAP): a fenced
                    # shell left mapped with `ready` permanently set would
                    # spin every parked FetchResult in a tight wakeup /
                    # store-load loop until its deadline (worker
                    # exhaustion). Unmapped, fetchers fall to the store
                    # tombstone path at the ordinary 0.05s cadence.
                    self._retire_local_round(state, rnd.round_key)
                    # Wake currently-parked fetchers/fence waiters; they
                    # re-check state, find the round unmapped, and stop
                    # event-parking on this object.
                    rnd.ready.set()
                    return False
                # The round dtype decides the committed encoding: "u8"
                # gathers (opaque packed payloads, e.g. gdn2c) stay raw
                # bytes instead of being widened 4x into f32.
                wire = combined.to_wire(dtype=rnd.dtype)
                merged = combined
            elif rnd.merge == "consensus_rda":
                # Non-linear: gather EVERY peer's raw direction, then run
                # the single tempered merge. A regional pre-reduction
                # would normalize an average instead of averaging
                # normals, which is a different -- and wrong -- answer.
                combined = SparseRDAAccumulator(
                    rnd.numel,
                    max_amplification=rnd.local.max_amplification,
                )
                combined.absorb(rnd.local)
                for _key, partial in sorted(partials.items()):
                    combined.absorb(partial)
                vector, rda_metrics = combined.merge()
                wire = encode_payload(vector, rnd.dtype)
                merged = combined
                for name, value in rda_metrics.items():
                    self._record(f"rda_{name}", float(value))
            else:
                # Canonical order: local region first, then peers by key.
                parts = {self.region: rnd.local}
                for key, partial in partials.items():
                    parts[f"peer:{key}"] = partial
                merged = combine_regions(parts, numel=rnd.numel)
                wire = encode_payload(merged.mean(), rnd.dtype)
        except (MergeError, csrda_wire.CsrdaWireError) as exc:
            logger.error("commit failed for %s: %s", rnd.round_key, exc)
            self._record("commit_errors")
            if rnd.merge == "csrda" and isinstance(
                exc, csrda_wire.CsrdaWireError
            ):
                # A result ENCODE failure is deterministic in the folded
                # state (e.g. finite f32 sums that overflowed to inf during
                # accumulation): every retry fails identically, and before
                # this arm the exception escaped the MergeError-only catch
                # and left `committing` latched forever -- defeating fences,
                # eviction and terminal release. Terminal per section 5.8:
                # poison durably, fence, release, retire.
                self._poison_csrda_round(
                    state.run_id, rnd.round_key,
                    f"result encode failed: {exc}",
                )
                with rnd.lock:
                    rnd.fenced = True
                    rnd.committing = False
                    rnd.local.release_arrays()
                    rnd.peer_partials.clear()
                self._retire_key(state, rnd.round_key)
                return False
            with rnd.lock:
                rnd.committing = False
                if rnd.fenced:
                    # A fence/retire landed mid-merge: the round is terminal
                    # and will never retry -- free its arrays NOW instead of
                    # pinning them until stale eviction an hour away.
                    if rnd.merge == "csrda":
                        rnd.local.release_arrays()
                    else:
                        rnd.local.release_payloads()
                    rnd.peer_partials.clear()
            return False
        # DURABLE BEFORE VISIBLE: a result served even once is a promise, so
        # it must survive a crash BEFORE any fetcher can see it. The store's
        # rounds-table insert is also the fence-vs-commit linearization
        # point: if a fence tombstone beat us, this commit must vanish
        # without ever publishing; if a crash-recovered commit beat us, the
        # STORED bytes are the promise and we publish those.
        authoritative = wire
        merged_weight = merged.weight
        merged_contributors = len(merged.contributors)
        included_blob = b""
        getter = getattr(merged, "included_blob", None)
        if callable(getter):
            included_blob = bytes(getter() or b"")
        # A0 tap (review A0 #2/#4b): resolved BEFORE the store write only
        # to decide whether to capture the authoritative cid put_round
        # already computes (the commit thread must never re-hash the
        # payload). The notify itself happens at the very END of this
        # function, AFTER the in-memory publication -- a wedged tap can
        # never delay the winner's visibility. Env unset: tap is None and
        # cid_out stays None (zero extra work).
        _tap = (
            getattr(self.store, "journal_tap", None)
            if self.store is not None
            else None
        )
        _tap_cid: list | None = [] if _tap is not None else None
        # Track B (Review r1): the DURABLE row's metadata for the journal.
        # The serving path reloads the winner only when its bytes differ
        # (below); an equal-bytes re-commit keeps our recomputation's
        # weight/contributors in memory, which is fine for serving but
        # would journal the recomputation instead of the promise.
        _tap_meta: dict | None = {} if _tap is not None else None
        if self.store is not None:
            try:
                stored = self.store.put_round(
                    run_id=state.run_id,
                    round_key=rnd.round_key,
                    dtype=rnd.dtype,
                    payload=wire,
                    weight=merged.weight,
                    contributors=len(merged.contributors),
                    committed_at=time.time(),
                    included_digests=included_blob or None,
                    # min-anchor retention (integration r2 #4): the store
                    # tracks each box's committed progress so protection
                    # follows the slowest registered participant.
                    # Expected boxes only (Review final-round #7): a
                    # vanished learner's progress row would pin min-anchor
                    # retention until TTL; learner replay rides the same
                    # retained span as the slowest OWNER.
                    # Expected boxes only, NO fallback (confirm #6): with
                    # no known owners nothing anchors — retention then uses
                    # the group-max fallback, which never pins on learners.
                    csrda_boxes=(
                        tuple(
                            sorted(
                                set(
                                    int(b)
                                    for b in merged.contributor_boxes
                                )
                                & self._csrda_expected_boxes(state)
                            )
                        )
                        if rnd.merge == "csrda"
                        and hasattr(merged, "contributor_boxes")
                        else None
                    ),
                    cid_out=_tap_cid,
                    meta_out=_tap_meta,
                )
            except Exception as exc:  # noqa: BLE001 - fail closed
                # The promise could not be durably established; publishing
                # anyway would let concurrent re-committers expose
                # different bytes. The round stays uncommitted and the
                # sweeper retries.
                logger.error(
                    "commit persistence failed for %s: %s", rnd.round_key, exc
                )
                self._record("commit_persist_failures")
                with rnd.lock:
                    rnd.committing = False
                    if rnd.fenced:
                        # Same terminal-release rule as the merge-failure
                        # arm: a mid-merge fence means no retry will ever
                        # run; do not pin the arrays until stale eviction.
                        if rnd.merge == "csrda":
                            rnd.local.release_arrays()
                        else:
                            rnd.local.release_payloads()
                        rnd.peer_partials.clear()
                return False
            if stored is None:
                # Fence won: this key is tombstoned everywhere.
                with rnd.lock:
                    rnd.fenced = True
                    rnd.committing = False
                    if rnd.merge == "csrda":
                        rnd.local.release_arrays()
                    else:
                        rnd.local.release_payloads()
                    rnd.peer_partials.clear()
                self._record("commits_lost_to_fence")
                return False
            authoritative = stored
            if stored != wire:
                # A concurrent committer (crash-recovered or the other
                # relay) won the INSERT: the stored bytes are the promise,
                # and their METADATA must be adopted with them. Serving the
                # winner's bytes under this recomputation's dtype label
                # would misdecode them at every client (live since rounds
                # can be "u8" or "f32"; weight/contributors were wrong here
                # all along).
                row = self.store.load_round(
                    run_id=state.run_id, round_key=rnd.round_key
                )
                if row is not None and not self._row_is_terminal(row):
                    with rnd.lock:
                        rnd.dtype = row["dtype"]
                    merged_weight = float(row["weight"])
                    merged_contributors = int(row["contributors"])
                    # The winner's INCLUSION blob is part of its promise
                    # (code-review r1, Review #6): publishing the loser's
                    # blob under the winner's bytes mis-attributes own-
                    # delta subtraction at every client.
                    included_blob = bytes(
                        row.get("included_digests") or b""
                    )
        with rnd.lock:
            if rnd.fenced and self.store is None:
                # Memory-only deployment: the in-round flag is the
                # linearization point instead of the store row.
                rnd.committing = False
                self._record("commits_lost_to_fence")
                return False
            rnd.committed = authoritative
            rnd.committed_weight = merged_weight
            rnd.committed_contributors = merged_contributors
            rnd.included_digests = included_blob
            rnd.committed_ts = time.monotonic()
            rnd.durable = self.store is not None
            rnd.committing = False
            if rnd.merge == "csrda":
                # Post-commit memory release (section 4): sums and partials
                # are freed NOW; identity sets stay for duplicate-retry acks.
                # The blob itself is RAM-TTL'd by the sweeper; the durable
                # store keeps serving after that.
                rnd.local.release_arrays()
                rnd.peer_partials.clear()
            else:
                # Same discipline for every other lane. A committed round's
                # inputs serve NOTHING: terminal rounds refuse folds and ship
                # no partials, yet the accumulator was pinning every
                # contribution payload (gather packets are views into them)
                # and every peer partial on top of the committed wire --
                # ~2x the round's bytes held until count-cap eviction.
                # Measured 2026-08-09 (relay_d relay): ~406 MB gdn2c gather
                # wire committing every ~70 s retained ~36 GB/h and OOM'd a
                # 125 GB box in 3.5 h. Identity/weight survive for the
                # post-commit acks (`len(rnd.local.contributors)`).
                rnd.local.release_payloads()
                rnd.peer_partials.clear()
            if expired and not have_all:
                self._record("rounds_committed_on_deadline")
                with state.lock:
                    got_nodes = sorted(
                        {
                            state.members[c].node_id
                            for c in rnd.local.contributors
                            if c in state.members
                        }
                    )
                    want_nodes = sorted(
                        {
                            m.node_id
                            for m in state.members.values()
                            if m.weight > 0.0 and getattr(m, "live", True)
                            and (
                                len(self.backbones) == 1
                                or m.region == self.region
                            )
                        }
                    )
                logger.info(
                    "round %s committed on deadline with %d contributors "
                    "nodes=%s missing=%s",
                    rnd.round_key, rnd.committed_contributors,
                    got_nodes,
                    sorted(set(want_nodes) - set(got_nodes)),
                )
            else:
                # Counted so the two are comparable at a glance. With only the
                # deadline counter, a fleet where EVERY round expired looked
                # exactly like a healthy one: the merges were correct, just a
                # full deadline stale, and no ratio existed to show it.
                self._record("rounds_committed_on_completion")
            rnd.ready.set()
        if expired and not have_all:
            # Outside rnd.lock: needs state.lock for membership, and taking
            # state.lock inside rnd.lock would invert the lock order.
            self._warn_if_node_identity_collapsed(state, rnd, merged)
        if _tap is not None:
            # A0 passive tap (STATELESS_FLEET.md §7, review A0 #2): the
            # LAST action of the success path, strictly AFTER the
            # in-memory publication (`rnd.committed` + `ready.set()`
            # above) so a wedged tap can never delay the winner's
            # visibility. Notify-only: lock-free, fs-free, never raises;
            # the writer fetches the bytes by the captured cid off-thread.
            # Track B: the result dtype label + committed merge metadata
            # ride along as three scalars already in hand -- the tree
            # RESULT's apply identity. Serving behavior is unchanged.
            _meta = _tap_meta or {}
            _tap.notify_round(
                state.run_id, rnd.round_key, len(authoritative),
                _tap_cid[0] if _tap_cid else None,
                dtype=str(_meta.get("dtype", rnd.dtype)),
                weight=_meta.get("weight", merged_weight),
                contributors=_meta.get("contributors", merged_contributors),
            )
        return True

    @staticmethod
    def _row_is_terminal(row) -> bool:
        _d = str(row["dtype"])
        return _d == "tombstone" or _d.startswith("terminal:") or _d in (
            "expired", "poison"
        )

    @staticmethod
    def _terminal_wire_dtype(dtype: str) -> str:
        _d = str(dtype)
        if _d == "tombstone":
            return "terminal:legacy"
        return _d

    # ---- waits of the collective round lanes (FetchResult, Barrier) ----------
    # Their callers are members of the existing tier and carry no signature on
    # these calls.  A wait never outlives its caller.  On a relay that serves
    # learners (it holds a learner verifier) the waits have a budget of their
    # own and a share per caller address, both checked before a place is
    # taken, and an upper bound; a call beyond them is answered at once, which
    # both calls' clients already handle (NOT_READY; a barrier not released).
    _FETCH_RESULT_MAX_WAIT_MS = 60_000     # honest result fetches wait at most 60 s per call
    _BARRIER_MAX_WAIT_MS = 900_000         # honest fleet barriers wait at most 900 s
    _BARRIERS_TRACKED = 16_384
    # Where learners are served a Barrier call is authenticated before anything
    # else (the caller's statement: a member of the existing tier or an owner
    # host, holding the composer id it names), one caller holds a bounded number
    # of barriers, and a barrier nobody has named for this long is dropped,
    # released or not (an honest wait lasts at most _BARRIER_MAX_WAIT_MS).
    _BARRIERS_PER_CALLER = 64
    _BARRIER_IDLE_TTL_S = 1_800.0
    _BARRIER_KEY_MAX_BYTES = 256
    _BARRIER_VALUE_MAX_BYTES = 4_096

    def _barrier_caller_check(self, request, context) -> str:
        """The verified caller's key (hex) or an abort; runs before any state is touched."""
        if (len(str(request.barrier_key).encode("utf-8", "replace")) > int(self._BARRIER_KEY_MAX_BYTES)
                or len(request.value) > int(self._BARRIER_VALUE_MAX_BYTES) or not request.barrier_key):
            self._record("barrier_refused_oversized")
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "barrier_refused: name or value too large")
        from mesh.runtime.backbone import mailbox_auth as _MA

        auth = None
        try:
            for k, v in context.invocation_metadata() or ():
                if str(k).lower() == _MA.POLL_AUTH_METADATA_KEY and v:
                    auth = bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("latin-1")
                    break
        except Exception:  # noqa: BLE001
            auth = None
        why = ""
        signer = b""
        try:
            parsed = _MA.verify_mailbox_poll_auth(
                auth, run_id=str(request.run_id), composer_id=int(request.composer_id),
                cursor=_MA.BARRIER_CURSOR,
                ack_through=_MA.barrier_binding(str(request.barrier_key), bytes(request.value)),
            )
            signer = bytes(parsed["node_pubkey"])
        except _MA.MailboxAuthError as exc:
            why = str(exc)
        if not why:
            holder = self._owner_host_slot_pubkey(str(request.run_id), int(request.composer_id)) or None
            if holder is None:
                holder = self._mailbox_member_pubkey(str(request.run_id), int(request.composer_id))
            if holder is None or bytes(holder) != signer:
                why = "not_the_member_named"
        if why:
            self._record("barrier_refused_caller")
            context.abort(grpc.StatusCode.UNAUTHENTICATED, f"barrier_caller_refused:{why[:120]}")
        return signer.hex()

    def _barrier_admit_new(self, state, caller: str, context) -> None:
        """Called under ``state.lock`` before a new barrier is added: expire, bound per caller, bound in total."""
        now = time.monotonic()
        ttl = float(self._BARRIER_IDLE_TTL_S)
        if now - float(state.__dict__.get("_barriers_swept", 0.0)) >= 1.0 or len(state.barriers) >= int(self._BARRIERS_TRACKED):
            state.__dict__["_barriers_swept"] = now
            for k in [k for k, b in state.barriers.items() if now - float(b.touched or 0.0) > ttl]:
                state.barriers.pop(k, None)
                self._record("barrier_expired")
        held = sum(1 for b in state.barriers.values() if b.creator == caller)
        if held >= int(self._BARRIERS_PER_CALLER):
            self._record("barrier_refused_caller_full")
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "barrier_refused: this caller holds too many barriers")
        if len(state.barriers) >= int(self._BARRIERS_TRACKED):
            _old = next((k for k, b in state.barriers.items() if b.released.is_set()), None)
            if _old is None:
                self._record("barrier_refused_table_full")
                context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "barrier table full")
            state.barriers.pop(_old, None)

    def _serves_learners(self) -> bool:
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        return getattr(dyn_rt, "learner_verifier", None) is not None

    def _anyone_can_call(self) -> bool:
        """True where callers nobody admitted reach this relay: its run is open to the public
        (open admission or a relay policy sealed) or it serves learners.  The protections of the
        fourth security round are switched on by this, not by an optional sealed block alone
        (the learner tier, owner hosting): a public run that leaves the optional block out is
        as open to the internet as one that seals it.  NOT everything is (unpublished engineering notes,
        section 4.2, lists what is left); the Poll caller check no longer is one of those: it runs
        on every public run (``_poll_caller_check``)."""
        return self._public_run_sealed() or self._serves_learners()

    def _collective_wait_admit(self, wait_ms: int, max_wait_ms: int, context):
        """``(wait in ms, token or None)`` for one FetchResult or Barrier wait."""
        wait_ms = max(0, int(wait_ms))
        if wait_ms <= 0 or not self._anyone_can_call():
            return wait_ms, None
        token = self._poll_wait_enter(cls="collective", address=self._peer_address_key(context))
        if token is None:
            self._record("collective_wait_refused")
            return 0, None
        return min(wait_ms, int(max_wait_ms)), token

    @staticmethod
    def _client_gone_fn(context):
        _is_active = getattr(context, "is_active", None)

        def _gone() -> bool:
            try:
                return callable(_is_active) and not _is_active()
            except Exception:  # noqa: BLE001
                return False

        return _gone

    @_gen_gated
    def FetchResult(self, request, context):
        if self._public_run_sealed() and self._caller_less_lane_refusal("FetchResult"):
            # The result fetch of the collective lane, which is closed on a public run
            # (Contribute): no round can be born there, the call has no caller authentication, and
            # a fetch arms clocks, pulls from peers and writes tombstones under a round key of the
            # caller's choosing.  Answered as a round that is not ready, which every client handles.
            yield pb.ResultChunk(status=pb.ResultChunk.NOT_READY)
            return
        _wait_ms, _wait_token = self._collective_wait_admit(
            int(request.wait_ms), self._FETCH_RESULT_MAX_WAIT_MS, context)
        try:
            yield from self._fetch_result(request, context, _wait_ms)
        finally:
            if _wait_token is not None:
                self._poll_wait_exit(_wait_token)

    def _fetch_result(self, request, context, wait_ms: int):
        state = self._run(request.run_id)
        deadline = time.monotonic() + (wait_ms / 1000.0)
        _client_gone = self._client_gone_fn(context)
        committer = self.committer_for(request.round_key)
        while True:
            _terminal_dtype = None
            with state.lock:
                rnd = state.rounds.get(request.round_key)
                blob = rnd.committed if rnd else None
                dtype = rnd.dtype if rnd else "f32"
                weight = rnd.committed_weight if rnd else 0.0
                contributors = rnd.committed_contributors if rnd else 0
                included_digests = (
                    bytes(getattr(rnd, "included_digests", b"") or b"")
                    if rnd is not None
                    else b""
                )
            if (
                blob is None and self.store is not None
                and request.round_key.startswith("csrda")
            ):
                cache_key = (request.run_id, request.round_key)
                flight = (request.run_id, "load", request.round_key)
                row = None
                hit = False
                wait_for_leader = False
                # Cache consult and flight claim are ONE critical section:
                # split, a follower could miss the cache an instant before
                # the leader published, then see no flight either and run a
                # second multi-hundred-MB load. The leader's finally below
                # publishes the row and drops the flight under this same
                # lock, so a follower always observes one or the other.
                with self._csrda_pull_lock:
                    self._purge_csrda_load_cache_locked()
                    cached = self._csrda_load_cache.get(cache_key)
                    if cached is not None:
                        row = cached[1]
                        hit = True
                    elif flight in self._csrda_pulls_inflight:
                        wait_for_leader = True
                    else:
                        self._csrda_pulls_inflight.add(flight)
                if wait_for_leader:
                    # A leader is reading; its row lands in the share cache,
                    # so the re-poll is a dict hit, not a second store read.
                    time.sleep(0.05)
                    continue
                try:
                    dtype_now = self.store.round_dtype(
                        run_id=request.run_id, round_key=request.round_key
                    ) if hit else None
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "FetchResult round_dtype %s: %s",
                        request.round_key, exc,
                    )
                    time.sleep(0.05)
                    continue
                if hit and dtype_now != row["dtype"]:
                    # The row mutated under the cache -- cleanup converts a
                    # committed csrda row into an expired marker in place at
                    # round TTL, and the marker (a client FATAL) must never
                    # be shadowed by the payload it replaced. The dtype
                    # check is index-only; the expensive blob read stays
                    # shared. Invalidate and re-poll (the next pass claims
                    # the flight and loads fresh).
                    with self._csrda_pull_lock:
                        self._csrda_load_cache.pop(cache_key, None)
                    continue
                if not hit:
                    try:
                        row = self.store.load_round(
                            run_id=request.run_id, round_key=request.round_key
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "FetchResult load_round %s: %s",
                            request.round_key, exc,
                        )
                        row = None
                    finally:
                        with self._csrda_pull_lock:
                            self._csrda_pulls_inflight.discard(flight)
                            if row is not None:
                                # A missing row is never cached (a fresh
                                # commit must become visible promptly);
                                # in-place mutations of cached rows are
                                # caught by the dtype revalidation above.
                                self._csrda_load_cache[cache_key] = (
                                    time.monotonic(), row
                                )
                                while (
                                    len(self._csrda_load_cache)
                                    > _CSRDA_LOAD_CACHE_MAX
                                ):
                                    self._csrda_load_cache.popitem(last=False)
                if row is not None and not self._row_is_terminal(row):
                    blob = row["payload"]
                    dtype = row["dtype"]
                    weight = float(row["weight"])
                    contributors = int(row["contributors"])
                    included_digests = bytes(row.get("included_digests") or b"")
                    if rnd is not None:
                        # The durable row is terminal: the local shell can
                        # never legally commit past it -- retire it now
                        # (fenced + release under its own lock) instead of
                        # letting it pin fragment arrays until the sweeper.
                        self._retire_local_round(state, request.round_key)
                elif row is not None:
                    _terminal_dtype = self._terminal_wire_dtype(row["dtype"])
            elif blob is None and self.store is not None:
                # Durable fallthrough: a committed result must stay
                # fetchable across relay restarts and memory eviction --
                # a result served once is a promise. Tombstoned keys stay
                # unserved (nobody applied them; NOT_READY is the truth).
                try:
                    row = self.store.load_round(
                        run_id=request.run_id, round_key=request.round_key
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "FetchResult load_round %s: %s",
                        request.round_key, exc,
                    )
                    row = None
                if row is not None and not self._row_is_terminal(row):
                    blob = row["payload"]
                    dtype = row["dtype"]
                    weight = float(row["weight"])
                    contributors = int(row["contributors"])
                    included_digests = bytes(row.get("included_digests") or b"")
                elif row is not None:
                    _terminal_dtype = self._terminal_wire_dtype(row["dtype"])
            if blob is not None:
                self._record("results_served")
                # Egress accounting. A gather result is peers*payload and
                # EVERY composer downloads it, so one fat outer round can be
                # gigabytes of fan-out -- if a freeze recurs with the lock
                # stats clean, this counter is the next suspect to check.
                self._record("results_streamed_bytes", float(len(blob)))
                head = pb.Header(
                    run_id=request.run_id,
                    round_key=request.round_key,
                    dtype=dtype,
                    total_bytes=len(blob),
                    weight=weight,
                    partial_contributors=contributors,
                )
                first = True
                for offset in range(0, len(blob), _CHUNK):
                    piece = blob[offset : offset + _CHUNK]
                    if first:
                        yield pb.ResultChunk(
                            header=head,
                            payload=piece,
                            status=pb.ResultChunk.READY,
                            included_digests=included_digests,
                        )
                        first = False
                    else:
                        yield pb.ResultChunk(payload=piece)
                if first:
                    yield pb.ResultChunk(
                        header=head,
                        payload=b"",
                        status=pb.ResultChunk.READY,
                        included_digests=included_digests,
                    )
                return
            if _terminal_dtype == "expired" and str(
                request.round_key
            ).startswith("csrda"):
                # B2 READ-REPAIR (b010 expiry-cascade fix): before serving
                # a fatal expired marker for a csrda round, walk the peer
                # relays once (single-flight; deferred-terminals so a
                # peer's own marker never shadows real bytes). Blob TTLs
                # differ across relays and eager replication is lossy — a
                # peer often still holds the exact committed bytes. On a
                # successful pull the store row is rehydrated and we serve
                # the payload instead of killing the consumer.
                _repaired = False
                for _peer_ep in list(self.peers):
                    try:
                        if self._pull_committed_csrda(
                            state, request.round_key, _peer_ep,
                            deferred_terminals=[],
                        ):
                            _repaired = True
                            break
                    except Exception:
                        continue
                if _repaired:
                    self._record("csrda_expired_read_repaired")
                    _rrow = self.store.load_round(
                        run_id=request.run_id, round_key=request.round_key
                    )
                    if _rrow is not None:
                        _rdtype = _rrow["dtype"]
                        _rpayload = _rrow["payload"]
                        if (
                            not self.store._is_terminal_dtype(str(_rdtype))
                            and _rpayload
                        ):
                            yield pb.ResultChunk(
                                header=pb.Header(
                                    run_id=request.run_id,
                                    round_key=request.round_key,
                                    dtype=str(_rdtype),
                                    total_bytes=len(_rpayload),
                                ),
                                payload=_rpayload,
                                status=pb.ResultChunk.READY,
                            )
                            return
            if _terminal_dtype is not None:
                # TRUNK_LANE_REDESIGN v7 §2.2: a terminal outcome is SERVED
                # (dtype "terminal:<reason>" / "expired"), never suppressed
                # into NOT_READY-forever -- the ae66 laggard could not
                # distinguish "not yet" from "never" and spiraled.
                self._record("terminal_results_served")
                yield pb.ResultChunk(
                    header=pb.Header(
                        run_id=request.run_id,
                        round_key=request.round_key,
                        dtype=_terminal_dtype,
                        total_bytes=0,
                        weight=0.0,
                        partial_contributors=0,
                    ),
                    payload=b"",
                    status=pb.ResultChunk.READY,
                )
                return
            # Not the committer and nothing local yet: pull it across once the
            # committer has decided, then cache so our own clients are served
            # locally from here on. Publish rounds ("-pr", gdn2c prereduce)
            # pull SHELL-LESS: only the reduce leader ever contributes, so a
            # non-leader region has no local Round -- the key suffix gates
            # the pull, rate-capped so parked fetchers do not hammer the
            # committer every poll iteration.
            if (not self._is_committer(request.round_key)) and (
                not request.round_key.startswith("csrda")
            ) and (
                rnd is not None
                or request.round_key.endswith("-pr")
                # gen-20: a LATE contributor's relay may have NO local
                # round at all (its region's round retired, or the box
                # arrived after 'already committed') -- for gdn2c base
                # keys that meant no pull ever engaged and the committed
                # bytes on the committer were unreachable from here:
                # NOT_READY forever. The shell-less pull (same
                # single-flight + 0.5s rate cap as "-pr") closes it.
                or request.round_key.startswith("rda-gather-gdn2c")
            ):
                pull_due = True
                pull_flight = None
                if rnd is None:
                    # SINGLE-FLIGHT + rate cap: the peer RPC inside
                    # _pull_committed can block for peer_timeout_s, and
                    # every parked fetcher loops here -- without the
                    # in-flight claim they would stack a new blocking pull
                    # every cadence tick and exhaust the worker pool when
                    # the committer is dead (Review r1 #13).
                    pull_key = (request.run_id, request.round_key)
                    pull_flight = (request.run_id, "prpull",
                                   request.round_key)
                    now = time.monotonic()
                    with self._csrda_pull_lock:
                        pull_due = (
                            now >= self._pr_pull_next.get(pull_key, 0.0)
                            and pull_flight not in
                            self._csrda_pulls_inflight
                        )
                        if pull_due:
                            self._pr_pull_next[pull_key] = now + 0.5
                            while len(self._pr_pull_next) > 4096:
                                self._pr_pull_next.popitem(last=False)
                            self._csrda_pulls_inflight.add(pull_flight)
                if pull_due:
                    try:
                        pulled = self._pull_committed(
                            state, request.round_key, committer
                        )
                    finally:
                        if pull_flight is not None:
                            with self._csrda_pull_lock:
                                self._csrda_pulls_inflight.discard(
                                    pull_flight
                                )
                    if pulled:
                        continue
            # csrda pull: durable, single-flight, shell or no shell (WSC_CSRDA_MERGE.md section 4.9): a region
            # whose boxes were all late has no local Round, but its boxes
            # still fetch HERE. Pull once (single-flight), persist to the
            # local store so the cache is durable, then serve.
            #
            # ae85 (2026-08-25): under SINGLE_HOME `_is_committer` is True
            # for EVERY key, which silently disabled this pull (and left
            # the v37 eager prefetch with no candidates) on every relay --
            # mirrors never hydrated, so a box that fell behind at genesis
            # could never catch up from its region relay, and
            # no-offer-while-behind then kept it from ever contributing:
            # permanent trunk islanding of half the fleet. A mirror must
            # pull-through REGARDLESS of SINGLE_HOME: pulling a COMMITTED
            # result is read-only replication (put_round is idempotent and
            # never overwrites a terminal row) -- none of the ae32
            # fence-forwarding hazard SINGLE_HOME exists for. This demand
            # path is THE hydrator (prefetch still needs a local shell).
            # Ownership is not derivable from the key hash under
            # SINGLE_HOME (rounds live where contributions landed), so
            # walk the hash pick first, then every other peer. Guards
            # (Review review 2026-08-25, all four blockers):
            #   - wait_ms > 0: peer pulls use wait_ms=0, so a peer
            #     answering a pull NEVER fans out to ITS peers (real
            #     clients always long-poll with wait_ms > 0).
            #   - no pull while WE are the round's decider and the local
            #     shell is uncommitted: under SINGLE_HOME every local
            #     shell is ours (commit or tombstone is the sweeper's
            #     job, deadline or not) -- never import a peer's
            #     diagnosis over a live accumulator. Under the hash
            #     topology only the hash committer decides; a
            #     NON-committer with an accumulating shell (it received
            #     contributions and shipped a partial) MUST still pull
            #     the committer's result or its clients starve (pinned
            #     by test_full_round_two_regions_bitwise_replication).
            #   - 0.5s per-key rate cap (same as "-pr"): the shell-less
            #     wait loop spins at 0.05s, and single-flight only
            #     coalesces CONCURRENT callers, not retries.
            #   - short per-peer timeout bounded by the client's own
            #     deadline: a dead hash pick must not hold the flight
            #     for peer_timeout_s while the true owner sits ready.
            #   - a peer's terminal (expired/poison/tombstone) is
            #     DEFERRED: persisted only if no peer has a payload --
            #     first-READY was only authoritative when the single
            #     hashed committer was the only peer dialed.
            if (
                request.round_key.startswith("csrda")
                and self.store is not None
                and len(self.backbones) > 1
                and int(request.wait_ms) > 0
                and not (
                    rnd is not None
                    and rnd.committed is None
                    and (
                        self._dest_split_home()
                        or committer == self.backbone_self
                    )
                )
            ):
                # LOOKAHEAD GUARD (ae90 Send-Queue-full postmortem): the
                # trainer hose fetches AHEAD of the committed frontier by
                # design; without this guard every not-yet-committed
                # lookahead fetch triggered a cross-relay pull walk, tens
                # per second, and the gossip send queues to the peer relay
                # overflowed -- relay_c dropped its OWN evidence acks and
                # poll replies on the floor (libp2p "Send Queue full"),
                # which presented as the evidence lane being dead. Pull
                # ONLY behind our own live-shell frontier: a relay with
                # current shells (the home) never pulls for future rounds,
                # while an empty-shelled mirror (the ae85 catch-up case
                # this pull exists for) has no frontier and stays
                # unrestricted.
                _fb = csrda_wire.parse_round_key_fb(request.round_key)
                _frontier = None
                with state.lock:
                    for _rk in state.rounds:
                        if _rk.startswith("csrda"):
                            _pf = csrda_wire.parse_round_key_fb(_rk)
                            if _pf is not None and (
                                _frontier is None or _pf > _frontier
                            ):
                                _frontier = _pf
                if (
                    _fb is not None
                    and _frontier is not None
                    and _fb > _frontier
                ):
                    # STRICTLY ahead of every shell we hold: pure hose
                    # lookahead. == frontier is a LIVE round we are not
                    # the decider for (the earlier gate excluded ours):
                    # its result can legitimately exist at the committer.
                    self._record("csrda_pull_skipped_lookahead")
                    _due = False
                else:
                    _ck = (request.run_id, "csrda-pull", request.round_key)
                    _now = time.monotonic()
                    with self._csrda_pull_lock:
                        _due = _now >= self._pr_pull_next.get(_ck, 0.0)
                        if _due:
                            self._pr_pull_next[_ck] = _now + 2.0
                            while len(self._pr_pull_next) > 4096:
                                self._pr_pull_next.popitem(last=False)
                if _due:
                    _deferred: list = []
                    _pulled = False
                    for _peer in [committer] + [
                        b for b in self.backbones if b != committer
                    ]:
                        if _peer == self.backbone_self:
                            continue
                        if self._pull_committed_csrda(
                            state,
                            request.round_key,
                            _peer,
                            timeout_s=min(
                                5.0,
                                max(0.5, deadline - time.monotonic()),
                            ),
                            deferred_terminals=_deferred,
                        ):
                            _pulled = True
                            break
                    if not _pulled and _deferred:
                        _pulled = self._persist_deferred_csrda_terminal(
                            state, request.round_key, _deferred[0]
                        )
                    if _pulled:
                        continue
            # NEVER-BORN GAP CLOCK (2026-08-26, af04 layer-7 true root):
            # a window every node skipped (all heads in flight across a
            # fold stall) leaves its round key with ZERO contributions —
            # no round object, no deadline clock, NOT_READY forever. Every
            # node's settlement then waits on it for the full fetch budget,
            # eating a transport worker per re-arm cycle until the lane
            # freezes (harness: zero commits after b8, cursors wedged, 12
            # exchanges pinned to run end) and the staleness fuse kills the
            # run. A SETTLE-flagged fetch (the caller attests it has PASSED
            # this round's window — prefetch/lookahead never sets it) arms
            # a gap clock; if no contribution births the round within the
            # commit envelope, the standard durable tombstone resolves the
            # gap fleet-uniformly (put_tombstone loses to any racing
            # commit by construction). Self-canceling: a late birth clears
            # the clock.
            if (
                getattr(request, "settle_probe", False)
                and request.round_key.startswith("csrda")
                and self.store is not None
                and rnd is None
            ):
                if not hasattr(self, "_gap_clocks"):
                    self._gap_clocks = {}
                _gk = (request.run_id, request.round_key)
                _gnow = time.monotonic()
                if _gk not in self._gap_clocks:
                    # One line per armed key: with this absent from a
                    # frozen run's log, the settle probes never reached
                    # the relay at all (client-side starvation).
                    logger.info(
                        "csrda_gap_clock_armed key=%s", request.round_key
                    )
                _garmed = self._gap_clocks.setdefault(_gk, _gnow)
                _gaccept = (
                    self.config.csrda_deadline_s
                    or self.config.round_deadline_s
                )
                # Never-born envelope (WP F): scaled with the measured
                # period so it stays > one boundary period at every
                # context length (memory: runaway-box-tombstones-future-rounds).
                _genvelope = (
                    (
                        self.config.csrda_commit_deadline_s
                        or (_gaccept + min(90.0, _gaccept))
                    ) + float(
                        os.environ.get("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "180")
                    )
                ) * self._cadence_factor()
                if _gnow - _garmed >= _genvelope:
                    self._gap_clocks.pop(_gk, None)
                    if self.store.put_tombstone(
                        run_id=request.run_id,
                        round_key=request.round_key,
                        fenced_at=time.time(),
                        reason="never_born",
                    ):
                        self._record("rounds_tombstoned_never_born")
                        logger.warning(
                            "round %s never received a contribution within "
                            "%.0fs of a settlement probe; tombstoning "
                            "(terminal:never_born, fleet-uniform gap skip)",
                            request.round_key, _genvelope,
                        )
                    # Either way a durable row now exists (ours or a
                    # racing commit) — the next pass serves it.
                    continue
                while len(self._gap_clocks) > 4096:
                    self._gap_clocks.pop(next(iter(self._gap_clocks)))
            elif rnd is not None and hasattr(self, "_gap_clocks"):
                # Born: the clock is moot.
                self._gap_clocks.pop((request.run_id, request.round_key), None)
            if time.monotonic() >= deadline:
                yield pb.ResultChunk(status=pb.ResultChunk.NOT_READY)
                return
            if _client_gone():
                # Nobody is waiting for this answer any more: a wait that
                # outlives its caller holds a worker for nothing.
                self._record("result_wait_ended_client_gone")
                return
            if rnd is not None:
                # Event-parked, long interval: with hundreds of concurrent
                # fetchers a 0.05s wakeup spin is thousands of wakeups/s of
                # pure scheduler churn.
                rnd.ready.wait(
                    timeout=min(0.5, max(0.01, deadline - time.monotonic()))
                )
            else:
                time.sleep(0.05)

    def _pull_committed_csrda(
        self,
        state: RunState,
        round_key: str,
        committer: str,
        timeout_s: float | None = None,
        deferred_terminals: list | None = None,
    ) -> bool:
        """Pull a committed csrda result from ``committer`` into the store.

        ``deferred_terminals`` (mirror fan-out mode): a peer's terminal
        answer (expired/poison/"terminal:*"/tombstone) is APPENDED as
        ``(dtype, blob)`` and False is returned so the caller keeps
        walking peers -- a non-owner's diagnosis must never shadow the
        true owner's payload (Review 2026-08-25 issue 1). When None (the
        legacy single-committer callers), expired/poison persist
        immediately as before.
        """
        flight_key = (state.run_id, round_key)
        with self._csrda_pull_lock:
            if flight_key in self._csrda_pulls_inflight:
                return False  # another fetcher is pulling; caller re-polls
            self._csrda_pulls_inflight.add(flight_key)
        try:
            stream = self._peer_stub(committer).FetchResult(
                pb.ResultRequest(
                    run_id=state.run_id, round_key=round_key, wait_ms=0
                ),
                timeout=(
                    self.config.peer_timeout_s
                    if timeout_s is None
                    else timeout_s
                ),
            )
            blob = b""
            dtype = "opaque"
            weight = 0.0
            contributors = 0
            ready = False
            for chunk in stream:
                if chunk.HasField("header"):
                    if chunk.status == pb.ResultChunk.READY:
                        ready = True
                    dtype = chunk.header.dtype or dtype
                    weight = chunk.header.weight
                    contributors = chunk.header.partial_contributors
                blob += chunk.payload
            if not ready:
                return False
            if dtype in ("expired", "poison"):
                if deferred_terminals is not None:
                    # Fan-out mode: remember the diagnosis, keep walking --
                    # another peer may hold the actual committed payload.
                    deferred_terminals.append((dtype, blob))
                    return False
                # Persist the remote TERMINAL diagnosis locally so our boxes
                # see it (put_round refuses to overwrite existing terminal
                # rows, so this is idempotent).
                try:
                    self.store.put_round(
                        run_id=state.run_id, round_key=round_key, dtype=dtype,
                        payload=blob, weight=0.0, contributors=0,
                        committed_at=time.time(),
                    )
                except Exception:  # noqa: BLE001
                    pass
                # A remote marker is just as terminal as a pulled result:
                # retire the local round too, or its accumulator keeps
                # folding (and pinning fragment arrays) for a key whose
                # outcome is already decided fleet-wide.
                self._retire_local_round(state, round_key)
                return True
            if dtype == "tombstone" or str(dtype).startswith("terminal:"):
                if deferred_terminals is not None:
                    # A legitimately fenced round (e.g. reason "empty") on
                    # the owner must eventually be MIRRORED, or this
                    # relay's boxes see NOT_READY-forever (the ae66
                    # spiral) -- but only after every peer has had the
                    # chance to produce a payload instead.
                    deferred_terminals.append((str(dtype), blob))
                return False
            # Durable BEFORE served locally -- the non-committer cache must
            # survive its own restart (section 5.6). put_round's
            # linearization keeps whatever landed first authoritative.
            _mirror_boxes = self._csrda_boxes_from_blob(blob)
            if _mirror_boxes:
                # Mirrors filter to THEIR known expected owners too
                # (confirm #6): learner rows must not pin mirror
                # retention. A mirror with no membership view persists no
                # rows and retention falls back to group-max.
                _mirror_boxes = tuple(
                    sorted(
                        set(int(b) for b in _mirror_boxes)
                        & self._csrda_expected_boxes(state)
                    )
                )
            stored = self.store.put_round(
                run_id=state.run_id, round_key=round_key, dtype=dtype,
                payload=blob, weight=float(weight),
                contributors=int(contributors), committed_at=time.time(),
                csrda_boxes=_mirror_boxes or None,
            )
            self._record("csrda_results_pulled_no_shell")
            if stored is not None:
                self._retire_local_round(state, round_key)
            return stored is not None
        except grpc.RpcError:
            self._record("result_pull_failures")
            return False
        finally:
            with self._csrda_pull_lock:
                self._csrda_pulls_inflight.discard(flight_key)


    def _persist_deferred_csrda_terminal(
        self, state: RunState, round_key: str, diag: tuple
    ) -> bool:
        """Persist a peer terminal diagnosis after the full peer walk
        produced no payload (mirror fan-out mode, Review 2026-08-25 issues
        1/5). expired/poison keep their dtype row (a client FATAL);
        "terminal:<reason>"/tombstone mirror via put_tombstone, exactly
        as the generic `_pull_committed` does."""
        dtype, blob = diag
        try:
            if dtype in ("expired", "poison"):
                self.store.put_round(
                    run_id=state.run_id, round_key=round_key, dtype=dtype,
                    payload=blob, weight=0.0, contributors=0,
                    committed_at=time.time(),
                )
            else:
                reason = (
                    dtype.split(":", 1)[1]
                    if ":" in dtype
                    else "legacy"
                )
                self.store.put_tombstone(
                    run_id=state.run_id, round_key=round_key,
                    fenced_at=time.time(), reason=reason or "legacy",
                )
        except Exception:  # noqa: BLE001
            return False
        self._retire_local_round(state, round_key)
        self._record("csrda_terminal_replicated")
        return True

    @staticmethod
    def _csrda_boxes_from_blob(blob: bytes):
        """Contributor boxes from a pulled CSRR via the cheap header peek
        (min-anchor progress on NON-committer relays — every box fetches
        from its HOME relay, so the home store needs the anchor too). None
        for markers/undecodable payloads: progress is best-effort there,
        the anchor falls back to group max."""
        try:
            _frag, _boundary, boxes = csrda_wire.peek_result_boxes(blob)
            return tuple(boxes)
        except csrda_wire.CsrdaWireError:
            return None

    def _pull_committed(self, state: RunState, round_key: str, committer: str) -> bool:
        try:
            stream = self._peer_stub(committer).FetchResult(
                pb.ResultRequest(
                    run_id=state.run_id, round_key=round_key, wait_ms=0
                ),
                timeout=self.config.peer_timeout_s,
            )
            blob = b""
            dtype = "f32"
            weight = 0.0
            contributors = 0
            ready = False
            included_digests = b""
            for chunk in stream:
                if chunk.HasField("header"):
                    if chunk.status == pb.ResultChunk.READY:
                        ready = True
                    dtype = chunk.header.dtype or dtype
                    weight = chunk.header.weight
                    contributors = chunk.header.partial_contributors
                if getattr(chunk, "included_digests", b""):
                    included_digests = bytes(chunk.included_digests)
                blob += chunk.payload
            if not ready:
                return False
            if str(dtype).startswith("terminal:"):
                # The authority answered a durable terminal: MIRROR it so
                # our own clients stop seeing NOT_READY-forever
                # (code-review r1, Review #8).
                if self.store is not None:
                    try:
                        self.store.put_tombstone(
                            run_id=state.run_id, round_key=round_key,
                            fenced_at=time.time(),
                            reason=str(dtype).split(":", 1)[1],
                        )
                    except Exception:  # noqa: BLE001 - served next pull
                        pass
                self._retire_local_round(state, round_key)
                return True
            # Durable BEFORE served locally, exactly like the csrda pull
            # path: the local store is what lets the sweeper evict this
            # round's bytes from RAM later (FetchResult falls through to the
            # store), and what keeps the cache across a restart. put_round's
            # INSERT OR IGNORE linearization keeps whatever landed first
            # authoritative, so a concurrent pull or crash-recovered row
            # cannot fork the served bytes.
            durable = False
            if self.store is not None:
                try:
                    stored = self.store.put_round(
                        run_id=state.run_id, round_key=round_key, dtype=dtype,
                        payload=blob, weight=float(weight),
                        contributors=int(contributors),
                        committed_at=time.time(),
                        included_digests=included_digests or None,
                        csrda_boxes=(
                            self._csrda_boxes_from_blob(blob)
                            if round_key.startswith("csrda")
                            else None
                        ),
                    )
                    if stored is None:
                        # A local tombstone/terminal row holds this key.
                        # Serving the pulled bytes anyway would contradict
                        # the durable fence this relay already promised its
                        # fencing clients; stay NOT_READY and let the
                        # client-side fence arbitration decide.
                        self._record("result_pulls_fenced")
                        return False
                    if stored is not None:
                        if stored != blob:
                            # A pre-existing row won the INSERT: adopt its
                            # metadata WITH its bytes -- pairing the local
                            # row's bytes with the committer's dtype label
                            # would misdecode them (rounds are "u8" or
                            # "f32" now, no longer uniformly f32).
                            row = self.store.load_round(
                                run_id=state.run_id, round_key=round_key
                            )
                            if row is not None and not self._row_is_terminal(
                                row
                            ):
                                dtype = row["dtype"]
                                weight = float(row["weight"])
                                contributors = int(row["contributors"])
                                # Inclusion travels WITH the bytes it
                                # describes (code-review r1, Review #6).
                                included_digests = bytes(
                                    row.get("included_digests") or b""
                                )
                        blob = stored
                        durable = True
                except Exception:  # noqa: BLE001 - cache stays RAM-only
                    self._record("result_pull_persist_failures")
                    logger.exception(
                        "could not persist pulled result %s; serving from "
                        "RAM only", round_key,
                    )
            with state.lock:
                rnd = state.rounds.get(round_key)
                if rnd is None and not self._round_is_retired(
                    state, round_key
                ):
                    # SHELL-LESS pull (publish/"-pr" rounds): this region
                    # never contributed, so no local Round exists to adopt
                    # the pulled bytes -- and without a durable store they
                    # were silently DROPPED, re-pulled forever, and the
                    # fetch loop starved. Materialize a committed shell so
                    # the pulled result is servable exactly once.
                    rnd = Round(
                        round_key=round_key,
                        numel=len(blob),
                        dtype=dtype,
                        created_at=time.monotonic(),
                        deadline=time.monotonic()
                        + self.config.round_deadline_s,
                        local=GatherAccumulator(0),
                        merge="gather",
                        # Cache shell -- same never-ship pre-arm as the
                        # fence shell (gen-15 empty-partial poison chain).
                        partial_shipped=True,
                    )
                    state.rounds[round_key] = rnd
            if rnd is not None:
                with rnd.lock:
                    # `committing` guard: a local deadline commit could be
                    # mid-merge, reading rnd.local outside the lock --
                    # neither stomp its publication nor free the arrays
                    # under it. It publishes the same store-linearized
                    # bytes; the fetch loop simply re-polls.
                    if rnd.committed is None and not rnd.committing:
                        rnd.committed = blob
                        rnd.dtype = dtype
                        rnd.committed_weight = weight
                        rnd.committed_contributors = contributors
                        rnd.included_digests = included_digests
                        rnd.committed_ts = time.monotonic()
                        rnd.durable = durable
                        # The non-committer's inputs are as dead as the
                        # committer's: this round is terminal here too.
                        rnd.local.release_payloads()
                        rnd.peer_partials.clear()
                        rnd.ready.set()
            self._record("results_pulled_from_committer")
            return True
        except grpc.RpcError:
            self._record("result_pull_failures")
            return False

    # -------------------------------------------------------------- mailbox --
    def _sealed_run_object(self) -> dict | None:
        """Return the authenticated sealed RunObject attached to this relay, if any."""
        disp = getattr(self, 'dyn_dispatcher', None)
        ctx = getattr(disp, 'context', None)
        rt = getattr(ctx, 'relay_runtime', None)
        ro = getattr(rt, 'ro', None)
        if isinstance(ro, dict):
            return ro
        direct_ro = getattr(self, 'dyn_run_object', None)
        if isinstance(direct_ro, dict):
            return direct_ro
        evl_ro = getattr(self, '_sealed_evl_run_object', None)
        if isinstance(evl_ro, dict):
            return evl_ro
        return None

    def _sealed_expert_lane_policy(self):
        """Return the cached typed SealedExpertLanePolicy from the relay's sealed RunObject."""
        ro = self._sealed_run_object()
        ro_id = id(ro) if ro is not None else 0
        cached = getattr(self, "_cached_sealed_expert_policy", None)
        if cached is not None and cached[0] == ro_id:
            return cached[1]
        from mesh.runtime.legacy_expert_profile import (
            DEFAULT_EXPERT_LANE_POLICY,
            extract_expert_lane_policy,
        )

        if ro is None:
            pol = DEFAULT_EXPERT_LANE_POLICY
        else:
            try:
                pol = extract_expert_lane_policy(ro)
            except Exception:
                pol = DEFAULT_EXPERT_LANE_POLICY
        self._cached_sealed_expert_policy = (ro_id, pol)
        return pol

    def _evl_migrate_evidence_enabled(self, run_id: str) -> bool:
        return bool(self._sealed_expert_lane_policy().migrate_evidence_on_takeover)

    def _takeover_redirect_for(self, run_id: str, dest: int) -> int | None:
        table = getattr(self, "_takeover_evidence_redirects", None)
        if not table:
            return None
        mapping = table.get(str(run_id))
        if not mapping:
            return None
        cur = int(dest)
        seen: set[int] = set()
        while cur in mapping and cur not in seen:
            seen.add(cur)
            cur = int(mapping[cur])
        return cur if cur != int(dest) else None

    def _migrate_takeover_evidence_mailboxes(
        self, run_id: str, old_to_new: dict[int, int]
    ) -> int:
        """Atomically migrate un-acked ``evidence_batch`` rows from a replaced owner's
        mailbox to the promoted adopter's mailbox so zero acknowledged evidence is lost."""
        redirects = getattr(self, "_takeover_evidence_redirects", None)
        if redirects is None:
            redirects = self._takeover_evidence_redirects = {}
        run_map = redirects.setdefault(str(run_id), {})
        state = self._run(run_id)
        total_migrated = 0
        for old_h, new_h in old_to_new.items():
            old_h = int(old_h)
            new_h = int(new_h)
            if old_h == new_h:
                continue
            run_map[old_h] = new_h
            old_box = state.mailbox(old_h)
            with old_box.arrival:
                ev_items = [
                    (seq, it)
                    for seq, it in old_box.items.items()
                    if str(it.header.kind) == "evidence_batch"
                ]
            if not ev_items:
                continue
            migrated_seqs: list[int] = []
            for seq, it in ev_items:
                self._store_mailbox_item(
                    state,
                    new_h,
                    it.header,
                    it.payload,
                    idem_key=str(it.header.idempotency_key),
                )
                migrated_seqs.append(int(seq))
            if migrated_seqs:
                if self.store is not None:
                    self.store.delete_mail_many(
                        run_id=run_id, composer_id=old_h, sequences=migrated_seqs
                    )
                with old_box.arrival:
                    for seq in migrated_seqs:
                        removed = old_box.items.pop(seq, None)
                        if removed is not None:
                            old_box.nbytes = max(0, old_box.nbytes - len(removed.payload))
                total_migrated += len(migrated_seqs)
        if total_migrated > 0:
            self._record("takeover_evidence_migrated", float(total_migrated))
        return total_migrated

    def _sealed_expert_lane_config(self) -> dict | None:
        """Extract the validated sealed expert_lane_config from the relay's RunObject."""
        ro = self._sealed_run_object()
        if ro is None:
            return None
        try:
            from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

            return extract_sealed_expert_lane_config(ro)
        except Exception:
            return None

    # -- evidence cohort at ingress (sealed owner_verify_cohort, trusted owner hosts) -------------------
    def _owner_verify_cohort_sealed(self) -> bool:
        """The run object's expert profile NAMES ``MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT`` as on (the
        default of a profile that does not name it is the owner slot's own check and nothing here)."""
        elc = self._sealed_expert_lane_config()
        env = elc.get("env") if isinstance(elc, dict) else None
        return isinstance(env, dict) and str(env.get("MESH_FEDERATED_RELORA_OWNER_VERIFY_COHORT", "")).strip() == "1"

    def _evidence_cohort_member(self, run_id: str, manifest, dest_slot: int):
        """THE INTERFACE of the cohort rule at a relay: whether the learner that made this evidence row is
        in the cohort of the row's expert and base version, as the owner slot ``dest_slot`` will judge
        it; None when no rule applies here. A relay must never be stricter than the slot: where it
        cannot know what the slot knows it answers True.

        This is the rule of ``SlotWorker._offer`` (mesh/runtime/expert_owner_host.py) with the same
        numbers: the sealed sample size and the fleet size every party resolves the same way. A rule
        that draws the cohort from something else (a signed learner census) replaces this method's body
        and keeps its contract."""
        pol = self._sealed_expert_lane_policy()
        if int(getattr(pol, "sample_k", 0) or 0) <= 0 or str(getattr(pol, "owner_hosting", "") or "") != "trusted_hosts":
            return None
        elc = self._sealed_expert_lane_config()
        env = elc.get("env") if isinstance(elc, dict) else None
        if isinstance(env, dict) and str(env.get("MESH_EVL_CENSUS", "")).strip() not in ("", "0"):
            # the run draws its cohorts from a signed learner census, with a cohort that widens while a
            # version stands: the relay's side of THAT rule (evidence_cohort_census.py), which takes for
            # everything the relay cannot know the value that admits more. None (no rule) where the
            # census module, the relay's census view or a first census is not there.
            return self._evidence_census_cohort_member(run_id, manifest)
        from mesh.runtime.expert_sync_scale import hash_sample_cohort_member, resolve_sampling_fleet_size

        slots = int(getattr(pol, "owner_host_slots", 0) or 0)
        fleet = resolve_sampling_fleet_size(pol, fallback_world_size=max(1, slots))
        if int(pol.sample_k) >= fleet - 1:
            return True
        return bool(hash_sample_cohort_member(
            layer_ordinal=int(manifest.key.layer_index), expert_id=int(manifest.key.expert_id),
            base_version=int(manifest.base_version), composer_id=int(manifest.composer_id),
            owner_id=int(dest_slot), sample_k=int(pol.sample_k), fleet_size=fleet))

    def _evidence_census_cohort_member(self, run_id: str, manifest):
        """The census rule at this relay (see ``_evidence_cohort_member`` for the contract)."""
        try:
            from mesh.runtime import expert_census as _EC      # the census lane's module
        except ImportError:
            return None
        view_of = getattr(self, "_expert_census_view", None)
        view = view_of(str(run_id)) if callable(view_of) else None
        rule = _EC.census_policy(self._sealed_run_object()) if view is not None else None
        if view is None or rule is None:
            return None
        from . import evidence_cohort_census as _ECC

        return _ECC.relay_cohort_member(
            _EC, rule, view.current(), layer_ordinal=int(manifest.key.layer_index), expert_id=int(manifest.key.expert_id),
            base_version=int(manifest.base_version), composer_id=int(manifest.composer_id),
            start_epoch=None)       # the slot's start epoch of a version is in no signed head yet

    def _evidence_cohort_refusal(self, run_id: str, manifest, dest_slot: int) -> str:
        """Why a learner's evidence row is refused at ingress for its cohort ("" when it is not).
        Nothing runs unless the run seals owner_verify_cohort; a rule that cannot be evaluated refuses
        nothing here (the owner slot still judges the row)."""
        if not self._owner_verify_cohort_sealed():
            return ""
        try:
            member = self._evidence_cohort_member(run_id, manifest, int(dest_slot))
        except Exception as exc:  # noqa: BLE001
            self._record("evidence_cohort_rule_failed")
            logger.warning("evidence cohort rule could not be evaluated at ingress: %s", str(exc)[:160])
            return ""
        if member is not False:
            return ""
        return (f"expert=moe{int(manifest.key.layer_index)}.expert{int(manifest.key.expert_id)}"
                f",base_version={int(manifest.base_version)},composer={int(manifest.composer_id)}")

    def _legacy_expert_lane_authorized(self) -> bool:
        """True only when the authenticated dyn run_object explicitly enables
        ``trunk_authority == 'legacy_home'`` with ``legacy_trunk_home.expert_lane == True``.
        All other ``--dyn-enable`` runs keep legacy unsigned protobuf publication lanes
        strictly disabled (A1 I-01/I-02).
        """
        ro = self._sealed_run_object()
        if not isinstance(ro, dict):
            return False
        try:
            from mesh.control import trunk_authority as _ta
            return _ta.legacy_trunk_home_enabled(ro) and bool(_ta.validate(ro).get('expert_lane', False))
        except Exception:
            return False

    def _require_signed_publication(self, context):
        """A1 I-01/I-02: legacy protobuf lanes carry no B RpcAuth/coverage."""
        if (hasattr(self, 'dyn_dispatcher') or os.environ.get('MESH_DYN_ENABLE') == '1') and not self._legacy_expert_lane_authorized():
            context.abort(grpc.StatusCode.FAILED_PRECONDITION,
                          'UNSUPPORTED_VERSION: signed dynamic publication RPC required')

    _REFUSAL_REASON_TOKEN = re.compile(r"^[a-z][a-z_]{0,47}$")
    _REFUSAL_REASONS_KEPT = 64

    def _say_mailbox_refusal(self, ack, *, leg: str):
        """A mailbox item this relay refused (evidence, control, state): counted BY REASON
        (``mailbox_refused.<reason>``) and said in the relay's log, the first of a reason and every
        256th.  The sender is answered with the reason and each check counts its own refusals, but no
        refusal reached the relay's log, and the counters reach no file: a relay that refused every
        row of every learner looked like a relay with nothing to do.  The reason is the refusal's
        leading words of lower-case letters (at most two); anything a caller wrote is left out, and
        the table holds at most 64 reasons."""
        try:
            if ack is None or bool(getattr(ack, "accepted", True)):
                return ack
            words = []
            for tok in str(getattr(ack, "error", "") or "").split(":")[:2]:
                tok = tok.strip()
                if not self._REFUSAL_REASON_TOKEN.match(tok):
                    break
                words.append(tok)
            reason = ".".join(words) or "other"
            with self._metrics_lock:
                table = self.__dict__.setdefault("_mailbox_refusals_by_reason", {})
                if reason not in table and len(table) >= self._REFUSAL_REASONS_KEPT:
                    reason = "other"
                n = table[reason] = int(table.get(reason, 0)) + 1
                self._metrics[f"mailbox_refused.{reason}"] = float(n)
            if n == 1 or n % 256 == 0:
                logger.warning("MAILBOX_ITEM_REFUSED reason=%s count=%d leg=%s", reason, n, leg)
        except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
            pass
        return ack

    @_gen_gated
    def Deliver(self, request_iterator, context):
        self._require_signed_publication(context)
        return self._say_mailbox_refusal(
            self._accept_mailbox(request_iterator, relayed=False, context=context), leg="deliver")

    @_gen_gated
    def RelayDeliver(self, request_iterator, context):
        self._require_signed_publication(context)
        # Relay-only RPC: calling it marks the item relayed, which skips the
        # fences and the evidence guard. Under a sealed relay policy the
        # caller must prove it is a relay in the current signed relay set.
        if self._relay_caller_runtime() is not None:
            from . import relay_caller_auth as _rca

            _first, request_iterator = _rca.peek_first(request_iterator)
            self._require_relay_caller(context, "RelayDeliver", _first)
        if getattr(self, "_vpc_only", False) and not self._peer_is_vpc(context):
            # The peer leg is relay<->relay only: under VPC-only a public
            # source cannot claim a relayed (pre-fenced) copy (Review urgent
            # r1 #4).
            self._record("relay_deliver_refused_public_source")
            context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                "relay_deliver_vpc_only: source is not a VPC peer",
            )
        return self._say_mailbox_refusal(
            self._accept_mailbox(request_iterator, relayed=True, context=context), leg="relay")

    @staticmethod
    def _peer_is_vpc(context) -> bool:
        try:
            peer = str(context.peer() or "")
        except Exception:  # noqa: BLE001
            return False
        # "ipv4:10.1.2.3:12345" / "ipv6:[::1]:12345"
        if peer.startswith("ipv4:"):
            host = peer[5:].rsplit(":", 1)[0]
        elif peer.startswith("ipv6:"):
            host = peer[5:].rsplit(":", 1)[0].strip("[]")
        else:
            return False
        return _is_vpc_endpoint(f"{host}:0")

    def _holder_cache_invalidate(self, run_id: str) -> None:
        for attr in ("_holder_cache", "_pending_fence_cache"):
            cache = getattr(self, attr, None)
            if cache is not None:
                cache.pop(run_id, None)
        # The lane-fence entry is AGED, not popped: the next caller refreshes
        # it while everyone else serves the previous tuple (single flight in
        # _lane_fenced). Popping turned every activation / mirror install
        # into a cold-start stampede of the whole Deliver pool.
        # Review review 2026-09-20 (P1): an EXPLICIT invalidation (activation,
        # retirement, withdrawal) must not be served stale -- the old
        # permissive tuple admitted a just-fenced writer while the refresh ran.
        # The entry is marked invalid and its generation bumped: callers wait
        # for the refresh, and a refresh that started before the bump does not
        # publish. TTL expiry (5 s) still serves the previous tuple.
        gate = getattr(self, "_lane_fence_gate", None)
        if gate is None:
            import threading as _threading
            gate = self._lane_fence_gate = _threading.Lock()
        with gate:
            inv = getattr(self, "_lane_fence_invalid", None)
            if inv is None:
                inv = self._lane_fence_invalid = set()
            inv.add(run_id)
            gens = getattr(self, "_lane_fence_gen", None)
            if gens is None:
                gens = self._lane_fence_gen = {}
            gens[run_id] = int(gens.get(run_id, 0)) + 1
            lfc = getattr(self, "_lane_fence_cache", None)
            if lfc is not None:
                hit = lfc.get(run_id)
                if hit is not None:
                    lfc[run_id] = (0.0, hit[1], hit[2])   # also fails the TTL fast path
        # The mirror memo is keyed on the authority's answer + local rows; any
        # activation / burn / withdrawal makes it stale (Review P1 #3).
        memo = getattr(self, "_assignment_mirror_last", None)
        if memo:
            memo.pop(run_id, None)

    # ---- assignment finality (R1) + lane fences / progress (R2) ---------
    # Shared contract: mesh/runtime/assignment_finality.py (module docstring).

    @staticmethod
    def _finality_sources() -> tuple:
        from mesh.runtime.assignment_finality import parse_sources

        return parse_sources(os.environ.get("MESH_ASSIGNMENT_FINALITY_SOURCES"))

    def _attestation_heads(self, run_id: str) -> dict:
        """{node: raw finality_attest head} from this relay's store."""
        import json as _json

        out = {}
        try:
            rows = self.store.load_promotion_heads(run_id)
        except Exception:  # noqa: BLE001 - no heads = no certificate finality
            return out
        for key, record_json in rows:
            if not str(key).startswith("finality_attest:node="):
                continue
            try:
                out[int(str(key).rsplit("=", 1)[1])] = _json.loads(record_json)
            except (ValueError, TypeError):
                continue
        return out

    def _assignment_finality(self, run_id: str, pen, parent, at_step: int) -> tuple:
        """(kind, detail) for activating PENDING ``pen`` (chained onto ``parent``)
        at ``at_step``, or raises AssignmentError with the refusal reason. Kinds
        in priority order: checkpoint (B13b), certificate, genesis."""
        from mesh.control.services import require_static_rpc
        require_static_rpc(self)  # A1 I-05 / AT-21, J §8.8 mount
        import json as _json

        from mesh.runtime.assignment_finality import (
            KIND_CERTIFICATE,
            KIND_CHECKPOINT,
            KIND_GENESIS,
            FinalityError,
            adopter_frontier_ok,
            certificate_key,
            certificate_step_key,
            changed_block,
            genesis_ok,
            verify_certificate,
        )
        from mesh.runtime.owner_assignment import AssignmentError, assignment_digest

        sources = self._finality_sources()
        # A PENDING chained onto burned, never-activated retries of the SAME block
        # (the coordinator's higher-term retry of a failed adoption): the finality
        # rules apply against the first ACTIVATED ancestor (2026-09-23 review P1:
        # a retry chained onto a failed adoption was refused ``certificate_base``).
        root, hops = self._activated_ancestor(run_id, pen, parent)
        chain_prev = None
        if hops:
            parent = root
            chain_prev = assignment_digest(root)
        reasons = []
        if KIND_CHECKPOINT in sources:
            visible = False
            probe = getattr(self.store, "finalized_checkpoint_step_visible", None)
            if probe is not None:
                try:
                    visible = bool(probe(run_id, int(at_step)))
                except Exception:  # noqa: BLE001
                    logger.exception("at_step visibility probe failed for %s", run_id)
            if visible:
                return KIND_CHECKPOINT, {"step": int(at_step)}
            reasons.append("checkpoint:no_final_record")
        slot = changed_block(pen, parent)
        if KIND_CERTIFICATE in sources and slot is not None:
            rows = self.store.load_promotion_heads(run_id, [certificate_key(slot)])
            if rows:
                try:
                    _head_step = int(_json.loads(rows[0][1]).get("step", -1))
                except Exception:  # noqa: BLE001 - verified (and refused) below
                    _head_step = -1
                if _head_step != int(at_step):
                    # the slot head moved on to a later attempt's certificate: the
                    # certificate THIS activation was proposed under, bound to its
                    # step, still verifies it (another intent never invalidates an
                    # in-flight activation)
                    bound = self.store.load_promotion_heads(run_id, [certificate_step_key(slot, int(at_step))])
                    if bound:
                        rows = bound
            if not rows:
                reasons.append("certificate:absent")
            else:
                try:
                    cert = _json.loads(rows[0][1])
                    verdict = verify_certificate(
                        cert, run_id=run_id, pending=pen, parent=parent, at_step=int(at_step),
                        current_attestations=self._attestation_heads(run_id),
                        max_lag_steps=int(os.environ.get("MESH_ASSIGNMENT_FINALITY_MAX_LAG_STEPS", "96") or 96),
                        chain_prev=chain_prev,
                    )
                except (FinalityError, ValueError, TypeError) as exc:
                    self._record("assignment_finality_certificate_refused")
                    reasons.append(f"certificate:{exc}")
                else:
                    # An ADOPTION (the block gains a holder) must adopt from a
                    # bank at or above the certified frontier: the adopter's
                    # durable evidence head (B12) carries its candidate tuples.
                    adopts = int(pen.node_of(slot)) != int(parent.node_of(slot)) or (
                        slot in parent.retired_slot_set and slot not in pen.retired_slot_set
                    )
                    problem = ""
                    if adopts:
                        from mesh.runtime.promotion import adoption_evidence_key

                        # the evidence bound to THIS digest at its CAS (a later attempt's
                        # evidence under the slot key never decides it). Migration of a
                        # PENDING accepted before the binding existed: the slot head is
                        # used ONLY when it was built for this very candidate
                        # (candidate_digest); anything else fails closed.
                        bound_rows = self.store.load_promotion_heads(
                            run_id, [adoption_evidence_key(slot) + f":digest={assignment_digest(pen)}"]
                        )
                        slot_rows = [] if bound_rows or os.environ.get("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "1") == "1" \
                            else self.store.load_promotion_heads(run_id, [adoption_evidence_key(slot)])
                        ev_rows = bound_rows or slot_rows
                        if not ev_rows:
                            problem = "adopter_evidence_missing"
                        else:
                            try:
                                evidence = _json.loads(ev_rows[0][1])
                            except ValueError:
                                problem = "adopter_evidence_unreadable"
                            else:
                                if not bound_rows and str(evidence.get("candidate_digest", "")) != assignment_digest(pen):
                                    problem = "adopter_evidence_unbound"
                                else:
                                    problem = adopter_frontier_ok(evidence, verdict["frontier"])
                    if problem:
                        self._record("assignment_finality_adopter_frontier_refused")
                        reasons.append(f"certificate:{problem}")
                    else:
                        return KIND_CERTIFICATE, {
                            "step": int(at_step), "quorum": verdict["quorum"],
                            "certificate_digest": str(cert.get("digest", "")),
                        }
        if KIND_GENESIS in sources:
            if genesis_ok(pen, parent, int(at_step)):
                return KIND_GENESIS, {"step": 0}
            reasons.append("genesis:chain_activated_past_step_0" if int(at_step) == 0 else "genesis:step!=0")
        raise AssignmentError("; ".join(reasons) or "no finality source enabled")

    def _adoption_binding_problem(self, run_id: str, pen) -> str:
        """'' when ``pen`` is not an adoption or its digest-bound evidence exists."""
        from mesh.runtime.owner_assignment import assignment_digest
        from mesh.runtime.promotion import adoption_evidence_key

        slot, _adopter, detail = self._pending_adoption_shape(run_id, pen)
        if slot is None:
            return "" if str(detail).startswith("not_an_adoption") else str(detail)
        digest = assignment_digest(pen)
        key = adoption_evidence_key(int(slot)) + f":digest={digest}"
        rows = self.store.load_promotion_heads(run_id, [key])
        if not rows:
            return f"missing:{key}"
        import json as _json

        try:
            record = _json.loads(rows[0][1])
        except ValueError:
            return f"unreadable:{key}"
        if str(record.get("assignment_digest", "")) != digest or str(record.get("candidate_digest", "")) != digest:
            return f"identity:{key}"
        if not self.store.evidence_candidate_tuples(rows[0][1]):
            return f"empty:{key}"
        return ""

    _ANCESTRY_MAX_HOPS = 32

    def _activated_ancestor(self, run_id: str, pen, parent):
        """(root, hops): walk from ``parent`` (the record ``pen`` chains onto) back
        through NEVER-ACTIVATED attempts -- burned (superseded without activation)
        adoptions that move the SAME block as ``pen`` -- to the first record that
        is not such an attempt. ``hops`` = the burned records skipped (empty when
        ``parent`` itself is the root). A hop that moves another block, an
        unknown parent or an ACTIVATED ancestor ends the walk there: the
        certificate is then checked against that record (and refused unless it
        is the certified base)."""
        import json as _json

        from mesh.runtime.assignment_finality import changed_block
        from mesh.runtime.owner_assignment import (
            OwnerAssignment,
            assignment_digest,
            identity_assignment,
        )

        loader = getattr(self.store, "load_burned_assignments", None)
        if loader is None:
            return parent, []
        try:
            burned = set(loader(run_id))
        except Exception:  # noqa: BLE001 - no ancestry proof: the direct rules apply
            return parent, []
        cur = parent
        hops = []
        want = None
        while len(hops) < self._ANCESTRY_MAX_HOPS:
            if assignment_digest(cur) not in burned:
                break
            grand = None
            grand_json = self.store.load_assignment_json_by_digest(run_id, str(cur.prev_digest))
            if grand_json:
                try:
                    grand = OwnerAssignment.from_json_dict(_json.loads(grand_json))
                except Exception:  # noqa: BLE001
                    grand = None
            if grand is None:
                ident = identity_assignment(
                    run_id=str(cur.run_id), generation=str(cur.generation),
                    owner_modulus=int(cur.owner_modulus), node_span=int(cur.node_span),
                )
                if assignment_digest(ident) == str(cur.prev_digest):
                    grand = ident
            if grand is None:
                break
            hop_block = changed_block(cur, grand)
            if want is None:
                want = changed_block(pen, cur)
            if hop_block is None or want is None or hop_block != want:
                break
            adopts = int(cur.node_of(hop_block)) != int(grand.node_of(hop_block)) or (
                hop_block in grand.retired_slot_set and hop_block not in cur.retired_slot_set
            )
            if not adopts:
                break   # a burned RETIREMENT is not a failed adoption attempt
            hops.append(cur)
            cur = grand
        if hops and changed_block(pen, cur) != want:
            return parent, []
        return cur, hops

    def _record_activation_finality(self, run_id: str, pen, parent, kind: str, at_step: int, detail: dict) -> None:
        """Durable receipt of WHICH finality kind activated ``pen`` (head
        ``assignment_activated:slot=<S>``); notify-only, never raises."""
        import json as _json

        from mesh.runtime.assignment_finality import ACTIVATED_SCHEMA, activated_key, changed_block
        from mesh.runtime.owner_assignment import assignment_digest

        try:
            slot = changed_block(pen, parent)
            if slot is None:
                return
            term = max(int(pen.term_of(s)) for s in pen.block_slots(int(slot)))
            record = {
                "schema": ACTIVATED_SCHEMA, "kind": str(kind), "step": int(at_step),
                "digest": assignment_digest(pen), "checkpoint_slot": int(slot),
                "revision": int(pen.revision), "writer_term": int(term), "detail": dict(detail),
                "activated_at": time.time(),
            }
            self.store.put_promotion_heads(run_id, [(activated_key(slot), _json.dumps(record, sort_keys=True))], time.time())
            self._record(f"assignment_activation_finality_{kind}")
            logger.info(
                "assignment_activated run=%s slot=%d revision=%d finality=%s step=%d",
                run_id, int(slot), int(pen.revision), str(kind), int(at_step),
            )
        except Exception:  # noqa: BLE001 - receipt only
            logger.exception("activation finality receipt failed for %s", run_id)

    @staticmethod
    def _lane_fences_enabled() -> bool:
        return os.environ.get("MESH_ASSIGNMENT_LANE_FENCES", "1") != "0"

    def _lane_fenced(self, run_id: str) -> tuple:
        """(composers, nodes) refused on every write lane: the PENDING-fenced
        composers plus promotion-retired composers -- except a holder whose
        block was retired COOPERATIVELY (a ``holder_drained:slot=<S>`` head
        stands: the planned-handoff holder keeps its learner lanes). Nodes are
        derived from composers through the roster layout. Cached briefly per
        run; invalidated with the holder caches at every activation."""
        if self.store is None or not self._lane_fences_enabled():
            return frozenset(), frozenset()
        cache = getattr(self, "_lane_fence_cache", None)
        if cache is None:
            cache = self._lane_fence_cache = {}
        now = time.monotonic()
        hit = cache.get(run_id)
        if hit is not None and now - hit[0] < 5.0:
            return hit[1], hit[2]
        # epsilon r27 (2026-09-20): single flight + stale-while-revalidate.
        # Every Deliver runs this fence; when the 5 s entry expired (or an
        # activation aged it) ~850 grpc workers missed together and each
        # re-ran 2+N store-lock reads (relay_d: 355 workers parked in
        # load_retired_member_reasons). One caller refreshes, the others
        # serve the previous tuple; only a cold start computes in parallel.
        import threading as _threading
        gate = getattr(self, "_lane_fence_gate", None)
        if gate is None:   # test doubles built without __init__
            gate = self._lane_fence_gate = _threading.Lock()
        inflight = getattr(self, "_lane_fence_inflight", None)
        if not isinstance(inflight, dict):
            inflight = self._lane_fence_inflight = {}
        invalid = getattr(self, "_lane_fence_invalid", None)
        if invalid is None:
            invalid = self._lane_fence_invalid = set()
        gens = getattr(self, "_lane_fence_gen", None)
        if gens is None:
            gens = self._lane_fence_gen = {}
        # Review re-review 2026-09-20: one election loop. A follower that wakes
        # without a published entry re-enters the election (it may become the
        # owner, always with the CURRENT generation); an owner whose refresh was
        # superseded by an invalidation discards its result and re-enters too,
        # so an obsolete tuple is never returned to a writer.
        # Review re-review #3: EVERY compute stays inside the election and only a
        # published (generation-validated) tuple is ever returned. Follower waits
        # do not consume the budget; only superseded owner refreshes do. Under
        # pathological churn (64 invalidations in a row) the fence fails CLOSED
        # with a transient refusal instead of admitting on an obsolete tuple.
        supersessions = 0
        deadline = time.monotonic() + 30.0   # one bound per invocation (Review re-review #4): a Deliver worker never waits longer
        while True:
            now = time.monotonic()
            if now >= deadline:
                self._record("lane_fence_wait_exhausted")
                raise _LaneFenceUnavailable(run_id)
            with gate:
                hit = cache.get(run_id)
                is_invalid = run_id in invalid
                if hit is not None and not is_invalid and now - hit[0] < 5.0:
                    return hit[1], hit[2]
                ev = inflight.get(run_id)
                if ev is not None:
                    if hit is not None and not is_invalid:
                        # TTL expiry: serve the previous tuple while the owner refreshes
                        self._record("lane_fence_served_stale")
                        return hit[1], hit[2]
                    waiter = ev   # cold start or explicit invalidation: wait for the refresh
                else:
                    waiter = None
                    ev = inflight[run_id] = _threading.Event()
                gen = int(gens.get(run_id, 0))
            if waiter is not None:
                self._record("lane_fence_waited")
                waiter.wait(timeout=max(0.0, min(30.0, deadline - time.monotonic())))
                continue   # re-elect: a published entry is served on the next pass
            try:
                result, published = self._lane_fenced_refresh(run_id, cache, gate, now, gen=gen)
            finally:
                with gate:
                    if inflight.get(run_id) is ev:
                        del inflight[run_id]
                ev.set()
            if published:
                return result
            supersessions += 1
            self._record("lane_fence_refresh_retry")   # superseded mid-refresh: recompute under the new generation
            if supersessions >= 64:
                self._record("lane_fence_refresh_exhausted")
                raise _LaneFenceUnavailable(run_id)

    def _lane_fenced_refresh(self, run_id: str, cache: dict, gate, now: float, gen=None) -> tuple:
        from mesh.runtime.assignment_finality import node_of_composer

        composers = set(self._pending_fenced_composers(run_id) or ())
        # RC7 (b129): the fence derives ONLY from the verdict persisted at retirement
        # (_retire_outgoing_holders judged the departure against ITS term window; a
        # cooperative drain is never retired). The old refresh re-exempted a retired
        # composer whenever ANY ``holder_drained:slot=B`` head existed, so a later,
        # unrelated handoff of the same block silently unfenced a dead holder's trunk
        # lane while Register still refused its composers.
        try:
            verdicts = self.store.load_retired_member_verdicts(run_id)
        except Exception:  # noqa: BLE001 - old store: no verdicts, fence every retired composer
            verdicts = {cid: {"verdict": "noncooperative"} for cid in self.store.load_retired_members(run_id)}
        for cid, row in verdicts.items():
            if str(row.get("verdict", "noncooperative")) != "cooperative":
                composers.add(int(cid))
        span = 1
        layout = None
        try:
            active_json, pending_json = self.store.load_assignments(run_id)
            record_json = active_json or pending_json
            if record_json:
                import json as _json

                from mesh.runtime.owner_assignment import OwnerAssignment

                span = int(OwnerAssignment.from_json_dict(_json.loads(record_json)).node_span)
            from mesh.runtime.active_assignment import node_composer_layout_from_env

            layout = node_composer_layout_from_env()
        except Exception:  # noqa: BLE001 - identity tiling below
            layout = None
        nodes = frozenset(node_of_composer(cid, node_span=span, layout=layout) for cid in composers)
        composers = frozenset(int(c) for c in composers)
        published = False
        with gate:
            gens = getattr(self, "_lane_fence_gen", None) or {}
            current = int(gens.get(run_id, 0))
            if gen is None or gen == current:
                cache[run_id] = (time.monotonic(), composers, nodes)
                inv = getattr(self, "_lane_fence_invalid", None)
                if inv is not None:
                    inv.discard(run_id)
                if len(cache) > 64:
                    cache.pop(next(iter(cache)))
                published = True
            else:
                self._record("lane_fence_refresh_superseded")   # invalidated mid-refresh: not published
        return (composers, nodes), published

    def _lane_fence_composer(self, run_id: str, composer_id: int) -> str:
        """'' = admitted; else 'ownership_fenced' for a fenced composer."""
        try:
            composers, _nodes = self._lane_fenced(run_id)
        except _LaneFenceUnavailable:
            self._record("lane_fence_unavailable")
            return "lane_fence_unavailable"
        except Exception:  # noqa: BLE001 - a fence must not crash the RPC
            logger.exception("lane fence (composer) failed for %s", run_id)
            return ""
        if int(composer_id) in composers:
            self._record("lane_fenced_composer")
            return "ownership_fenced"
        return ""

    def _lane_fence_node(self, run_id: str, node_id: int) -> str:
        """'' = admitted; else 'ownership_fenced' for a fenced node."""
        try:
            _composers, nodes = self._lane_fenced(run_id)
        except _LaneFenceUnavailable:
            self._record("lane_fence_unavailable")
            return "lane_fence_unavailable"
        except Exception:  # noqa: BLE001
            logger.exception("lane fence (node) failed for %s", run_id)
            return ""
        if int(node_id) in nodes:
            self._record("lane_fenced_node")
            return "ownership_fenced"
        return ""

    _NODE_PROGRESS_TRACKED = 65_536

    def _note_progress(self, run_id: str, node_id: int, lane: str) -> None:
        """In-memory last-accepted-write clock per (run, node, lane); the
        coordinator's hung-owner detector reads it as relay_progress heads."""
        table = getattr(self, "_node_progress", None)
        if table is None:
            table = self._node_progress = {}
        if not self._anyone_can_call():
            # as before
            lanes = table.setdefault(str(run_id), {}).setdefault(int(node_id), {})
            lanes[str(lane)] = time.time()
            return
        # A node id is a number its sender writes into a header (nothing binds it to the sender's
        # key): where anyone can call the table is bounded, kept in order of last write, and the
        # node that wrote longest ago makes room.  Every step below is one atomic operation on an
        # ordered dict (handler threads call this without a lock, and the reader takes none): a
        # node that is in the table is never out of it for a moment, and two threads that make
        # room at once cannot fail each other.
        nodes = table.get(str(run_id))
        if not isinstance(nodes, OrderedDict):
            nodes = table.setdefault(str(run_id), OrderedDict()) if nodes is None else nodes
            if not isinstance(nodes, OrderedDict):       # made before the run object was attached
                table[str(run_id)] = nodes = OrderedDict(nodes)
        node = int(node_id)
        lanes = nodes.get(node)
        if lanes is None:
            while len(nodes) >= int(self._NODE_PROGRESS_TRACKED):
                try:
                    nodes.popitem(last=False)
                except KeyError:
                    break
            lanes = nodes.setdefault(node, {})
        else:
            try:
                nodes.move_to_end(node)
            except KeyError:        # dropped by another thread this instant: it is written again below
                lanes = nodes.setdefault(node, lanes)
        lanes[str(lane)] = time.time()

    def _relay_progress_heads(self, run_id: str, keys) -> list:
        """Synthesized ``relay_progress:node=<N>`` rows (never stored)."""
        import json as _json

        table = getattr(self, "_node_progress", {}).get(str(run_id), {})
        out = []
        for key in keys:
            key = str(key)
            if not key.startswith("relay_progress:node="):
                continue
            try:
                node = int(key.rsplit("=", 1)[1])
            except ValueError:
                continue
            lanes = table.get(node)
            if not lanes:
                continue
            out.append((key, _json.dumps({
                "schema": "relay_progress:1", "node": node, "lanes": dict(lanes),
                "relay": str(getattr(self, "backbone_self", "")), "observed_at": time.time(),
            }, sort_keys=True)))
        return out

    def _content_floor(self, run_id: str, *, provisional_of: str = "") -> dict:
        """{key: (base, scale, checksum)}: the authority's committed content floor
        (store ``promotion_content_floor``), plus -- for a retry superseding the
        PENDING ``provisional_of`` -- the SOURCE tuple of each provisional head
        that PENDING persisted (the relabel is excluded, its source content is
        not). The highest (base, scale) per key wins; an unreadable floor table
        on a store without it contributes nothing."""
        import json as _json

        from mesh.runtime.backbone.store import provisional_head_source

        floor: dict = {}
        loader = getattr(self.store, "load_content_floor", None)
        if loader is not None:
            floor.update(dict(loader(run_id)))
        def _raise_floor(key, source):
            have = floor.get(str(key))
            b, sc = int(source[0]), int(source[1])
            if have is None or (b >= int(have[0]) and sc >= int(have[1])):
                floor[str(key)] = (b, sc, str(source[2]))
            elif b > int(have[0]) or sc > int(have[1]):
                # crossed source tuples: no dominating content exists -- fail closed
                # (round 7 P0; verify_adoption_evidence refuses the retry on it)
                from mesh.runtime.owner_assignment import AssignmentError

                raise AssignmentError(
                    f"content_floor_conflict: key {key}: {list(have)} vs {[b, sc, str(source[2])]} (no dominating tuple)"
                )

        if provisional_of:
            for key, record_json in self.store.load_promotion_heads(run_id):
                try:
                    record = _json.loads(record_json)
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(record, dict):
                    continue
                if str(key).startswith("adoption_evidence:") and (
                    str(record.get("assignment_digest", "")) == str(provisional_of)
                    or str(record.get("candidate_digest", "")) == str(provisional_of)
                ):
                    # the superseded PENDING's own verified evidence (the digest-bound
                    # copy, or -- a PENDING accepted before the floor table existed --
                    # the slot head still naming it): its candidate tuples are source
                    # content the authority accepted
                    for ev_key, entry in dict(record.get("keys") or {}).items():
                        try:
                            tup = entry["candidate"]
                            _raise_floor(ev_key, (int(tup[0]), int(tup[1]), str(tup[2])))
                        except Exception:  # noqa: BLE001 - a malformed row adds nothing
                            continue
                    continue
                if str(record.get("assignment_digest", "")) != str(provisional_of):
                    continue
                source = provisional_head_source(str(key), record)
                if source is None:
                    continue
                _raise_floor(key, source)
        return floor

    def _bind_standing_pending_evidence(self, run_id: str) -> bool:
        """Authority: bind the standing PENDING's slot evidence (accepted before the
        digest binding existed) to its digest + content floor, once (idempotent)."""
        import json as _json

        from mesh.runtime.owner_assignment import OwnerAssignment, assignment_digest
        from mesh.runtime.promotion import adoption_evidence_key

        try:
            _active, pending_json = self.store.load_assignments(run_id)
            if not pending_json:
                return False
            pen = OwnerAssignment.from_json_dict(_json.loads(pending_json))
            digest = assignment_digest(pen)
            slot, _adopter, _term = self._pending_adoption_shape(run_id, pen)
            if slot is None:
                return False
            bound_key = adoption_evidence_key(int(slot)) + f":digest={digest}"
            if self.store.load_promotion_heads(run_id, [bound_key]):
                return False
            rows = self.store.load_promotion_heads(run_id, [adoption_evidence_key(int(slot))])
            if not rows:
                return False
            evidence = _json.loads(rows[0][1])
            if str(evidence.get("candidate_digest", "")) != digest:
                return False
            floor = {k: tuple(v) for k, v in self.store.evidence_candidate_tuples(rows[0][1]).items() if len(v) == 3}
            return bool(self.store.bind_standing_evidence(
                run_id, digest, bound_key, _json.dumps(dict(evidence, assignment_digest=digest), sort_keys=True), floor,
            ))
        except Exception:  # noqa: BLE001 - migration is best effort; the retry rule fails closed
            logger.exception("standing PENDING evidence binding failed for %s", run_id)
            return False

    def _forward_to_authority(self, context, call):
        """A write forwarded to the assignment authority, with the authority's
        own refusal status and detail preserved (never an opaque UNKNOWN)."""
        try:
            return call()
        except grpc.RpcError as exc:
            code = exc.code() if callable(getattr(exc, "code", None)) else grpc.StatusCode.UNAVAILABLE
            detail = exc.details() if callable(getattr(exc, "details", None)) else repr(exc)
            self._record("assignment_forward_refusals")
            context.abort(code or grpc.StatusCode.UNAVAILABLE, str(detail or "")[:400])

    def _durable_promotion_heads(self, run_id: str, exclude_digests=()) -> dict:
        """Per-key promotion heads the adoption-evidence check may consult:
        expert keys only (no ``adoption_evidence:`` / control heads), and
        NEVER a head persisted by a BURNED attempt — a PENDING that failed
        after its CAS and was superseded by the higher-term retry. Its
        heads label the same content one base higher under a term nobody
        ever wrote under; consulting them makes the retry's (correct)
        candidate look stale. The store purges them at supersede time;
        this filter also covers a head replayed later under that digest."""
        import json as _json

        burned = set()
        loader = getattr(self.store, "load_burned_assignments", None)
        if loader is not None:
            try:
                burned = set(loader(run_id))
            except Exception:  # noqa: BLE001 - fail toward consulting less, never more
                burned = set()
        durable = {}
        for key, record_json in self.store.load_promotion_heads(run_id):
            if key.startswith("adoption_evidence:") or ":" in key.split("=")[0] and "slot=" in key:
                continue
            try:
                record = _json.loads(record_json)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(record, dict):
                continue
            if str(record.get("assignment_digest", "")) in burned:
                self._record("promotion_head_burned_skipped")
                continue
            if exclude_digests and str(record.get("assignment_digest", "")) in exclude_digests:
                # a provisional head of the PENDING the caller supersedes (its
                # source content is consulted through _content_floor instead)
                self._record("promotion_head_provisional_skipped")
                continue
            durable[key] = record
        return durable

    def _pending_fenced_composers(self, run_id: str):
        """Composers fenced during a PENDING promotion window (r2 P1-13
        made real): the OLD holders of every slot the pending record
        remaps. Escrow-only for them until the CAS resolves — a zombie
        old owner must not publish into the live lane mid-window. None or
        empty = no pending / nothing fenced."""
        if self.store is None:
            return None
        _active, pending = self.store.load_assignments(run_id)
        if not pending:
            return None
        cache = getattr(self, "_pending_fence_cache", None)
        if cache is None:
            cache = self._pending_fence_cache = {}
        hit = cache.get(run_id)
        if hit is not None and hit[0] == pending:
            return hit[1]
        try:
            import json as _json

            from mesh.runtime.owner_assignment import OwnerAssignment

            pen = OwnerAssignment.from_json_dict(_json.loads(pending))
            parent_json = self.store.load_assignment_json_by_digest(
                run_id, str(pen.prev_digest)
            )
            if parent_json:
                parent = OwnerAssignment.from_json_dict(
                    _json.loads(parent_json)
                )
            else:
                from mesh.runtime.owner_assignment import (
                    identity_assignment,
                )

                parent = identity_assignment(
                    run_id=str(pen.run_id),
                    generation=str(pen.generation),
                    owner_modulus=int(pen.owner_modulus),
                    node_span=int(pen.node_span),
                )
            fenced = frozenset(
                int(parent.holder_of(slot))
                for slot in range(int(pen.owner_modulus))
                if pen.holder_of(slot) != parent.holder_of(slot)
            ) | frozenset(
                # B11: a RETIRE pending moves no holder, but the dead
                # block's old composers must be fenced the moment the
                # pending stands (zombie owner publishing mid-window).
                int(parent.holder_of(slot))
                for block in (
                    pen.retired_slot_set
                    - getattr(parent, "retired_slot_set", frozenset())
                )
                for slot in pen.block_slots(int(block))
            )
        except Exception:
            logger.exception("pending assignment unparseable for %s", run_id)
            return None
        cache[run_id] = (pending, fenced)
        if len(cache) > 64:
            cache.pop(next(iter(cache)))
        return fenced

    def _holder_composers(self, run_id: str):
        """Current-holder composer set under the ACTIVE assignment, or None
        when no assignment exists (identity era — everything admitted).
        Cached per (run, active-json) so Deliver never parses per-frame."""
        if self.store is None:
            return None
        active, _pending = self.store.load_assignments(run_id)
        if not active:
            return None
        cache = getattr(self, "_holder_cache", None)
        if cache is None:
            cache = self._holder_cache = {}
        hit = cache.get(run_id)
        if hit is not None and hit[0] == active:
            return hit[1]
        try:
            import json as _json

            from mesh.runtime.owner_assignment import OwnerAssignment

            rec = OwnerAssignment.from_json_dict(_json.loads(active))
            holders = frozenset(int(c) for c in rec.holders)
        except Exception:
            logger.exception("active assignment unparseable for %s", run_id)
            return None
        cache[run_id] = (active, holders)
        if len(cache) > 64:
            cache.pop(next(iter(cache)))
        return holders

    def _capture_keyframe_heads(self, run_id: str, composer_id, frames, *, already_verified: bool = False) -> None:
        """Passive hydration-head capture from state ingest (pack-free
        learner joins, HYDRATION_DESIGN.md).

        Every owner KEYFRAME that transits this relay -- resume repair,
        self-heal, promotion, or the refresh lane -- updates the durable
        per-key latest-keyframe head. Patches are skipped (a relay cannot
        apply them); corrupt or hostile frames parse to None and are
        counted, never raised: this sits on the Deliver ingest path.

        B16 regression fix (Review convergence): every frame routes
        through the SAME fence predicate as PutKeyframeHead
        (``_keyframe_put_fence``: exact key-holder + pending + retired +
        per-key term equality) using the transport header's composer id.
        The old direct upsert let ANY delivering composer -- a zombie old
        owner, a non-holder -- shadow a head the RPC lane would have
        refused. Non-conforming frames are DROPPED and counted
        (``keyframe_head_capture_fenced``), never stored.
        """
        if self.store is None:
            return
        # DEFAULT OFF (Review A0 review #3): hydration head capture edits
        # serving GC-root behavior and must not ride the A0-pure tree.
        # Flip to "1" only at the hydration lane's own qualification.
        if os.environ.get("MESH_BACKBONE_KEYFRAME_HEADS", "0") != "1":
            return
        from mesh.runtime.backbone.store import (
            keyframe_head_fields_from_frame,
        )

        for frame in frames:
            try:
                fields = keyframe_head_fields_from_frame(frame)
                if fields is None:
                    continue
                if str(fields.get("run_id")) != str(run_id):
                    # The manifest's run must match the transport header's:
                    # a frame smuggled across runs must not seed a head.
                    self._record("keyframe_head_run_mismatches")
                    continue
                # THE shared fence (B16): identical predicate to the
                # PutKeyframeHead RPC, applied to keyframes AND tail
                # notes -- a fenced composer must not move either.
                fenced = (
                    ""
                    if already_verified
                    else self._keyframe_put_fence(run_id, int(composer_id), fields)
                )
                if fenced:
                    self._record("keyframe_head_capture_fenced")
                    continue
                if fields["kind"] == "keyframe":
                    accepted, _dup, _standing = self.store.put_keyframe_head(
                        run_id, frame, fields, time.time()
                    )
                    if accepted:
                        self._record("keyframe_heads_captured")
                else:
                    # Patches advance the key's VERSION TAIL only: the
                    # relay cannot apply them, but they prove the chain
                    # moved -- which is what makes head staleness
                    # observable (coverage alone never proves freshness).
                    if self.store.note_state_tail(
                        run_id, fields, time.time()
                    ):
                        self._record("keyframe_tails_captured")
            except Exception:  # noqa: BLE001 - ingest path must not raise
                self._record("keyframe_head_capture_errors")

    # ------------------------------------------------ expert version log --
    # EXPERT_VERSION_LOG.md Stage B, relay transport half. The log itself
    # (parse, sqlite index, replica bank, plan) lives in expert_log.py; this
    # section is ingest hooks, the three RPCs, peer replication and the
    # anti-entropy pull. Every entry point is gated by MESH_BACKBONE_EVL=1
    # AND a durable store; with the gate off nothing here allocates.
    @staticmethod
    def _evl_enabled() -> bool:
        return os.environ.get("MESH_BACKBONE_EVL", "0") == "1"

    def _require_evl_enabled(self, context):
        """RPC gate (same shape as _require_keyframe_heads_enabled): the
        EVL surface refuses UNAVAILABLE until the relay runs with the flag
        and a store, so a client never mistakes a half-configured relay
        for an empty one."""
        if not self._evl_enabled():
            self._record("evl_rpc_disabled")
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "evl_disabled: relay runs with MESH_BACKBONE_EVL off",
            )
        if self.store is None:
            self._record("evl_rpc_disabled")
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "evl_disabled: relay runs without a durable store",
            )

    def _evl_for(self, run_id: str):
        """Lazy per-run ExpertVersionLog (None when the lane is off or the
        relay has no store). Construction + start() run under the lock so
        two concurrent first-touches cannot open two logs on one sqlite
        namespace."""
        if (hasattr(self, 'dyn_dispatcher') or os.environ.get('MESH_DYN_ENABLE') == '1') and not self._legacy_expert_lane_authorized():
            return None  # A1 I-01: unsigned legacy log cannot publish coverage.
        if self.store is None or not self._evl_enabled():
            return None
        run_id = str(run_id)
        with self._evl_lock:
            log = self._evl.get(run_id)
            if log is not None:
                return log
            try:
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_own_en
                from mesh.runtime.backbone.expert_log import ExpertVersionLog

                _evl_rt, _evl_ro = self._dyn_relay_runtime_for_run(run_id)
                log = ExpertVersionLog(
                    run_id, self.store, record=self._record,
                    on_gap=self._evl_on_gap,
                    on_quarantine=self._evl_on_quarantine,
                    legacy_expert_lane_authorized=self._legacy_expert_lane_authorized(),
                    expert_lane_config=self._sealed_expert_lane_config(),
                    allow_epoch_reroot=bool(_evl_ro is not None and _dyn_own_en(_evl_ro)),
                )
                log.start()
            except Exception:  # noqa: BLE001 - never raises into ingest
                self._record("evl_open_errors")
                self._evl_warn("evl_open", "expert version log open failed for %s", run_id)
                return None
            self._evl[run_id] = log
            self._record("evl_logs_opened")
            return log

    def _evl_warn(self, key: str, msg: str, *args) -> None:
        """Throttled (60 s per key) WARNING with traceback: EVL paths sit on
        ingest/anti-entropy loops where a per-event log line is itself a
        hazard (the b010 logging-convoy lesson)."""
        now = time.monotonic()
        with self._metrics_lock:
            seen = getattr(self, "_evl_warn_at", None)
            if seen is None:
                seen = self._evl_warn_at = {}
            last = seen.get(key, 0.0)
            if now - last < 60.0:
                return
            seen[key] = now
        logger.warning(msg, *args, exc_info=True)

    def _evl_count_results(self, results) -> None:
        for res in results or ():
            try:
                accepted, _entry, reason = res
            except (TypeError, ValueError):
                continue
            # Transport-side counts; the log records its own evl_appended /
            # evl_refused through the shared _record callback.
            if accepted:
                self._record("evl_ingest_appended")
            else:
                self._record(f"evl_ingest_refused_{reason}")

    def _evl_ingest(self, run_id: str, composer_id, frames) -> list:
        """Passive ingest from the legacy mailbox lanes (fan-out and
        per-destination state): ONE append per unique upload, idempotent by
        cid inside the log, behind the caller's B5 fences. Never raises."""
        if (hasattr(self, 'dyn_dispatcher') or os.environ.get('MESH_DYN_ENABLE') == '1') and not self._legacy_expert_lane_authorized():
            return []
        if self.store is None or not self._evl_enabled():
            return []
        frames = [bytes(frame) for frame in frames]
        if not frames:
            return []
        log = self._evl_for(run_id)
        if log is None:
            return []
        frames = self._evl_fence_frames(run_id, composer_id, frames)
        if not frames:
            return []
        try:
            # No backpressure: this passive copy has no retry path.
            results = log.append_many(
                frames, composer_id=int(composer_id), backpressure=False,
            )
        except Exception:  # noqa: BLE001 - ingest path must not raise
            self._record("evl_ingest_errors")
            self._evl_warn("evl_ingest", "expert version log ingest failed for %s", run_id)
            return []
        self._evl_count_results(results)
        return list(results or ())

    def _evl_resolve_assignment(self, run_id: str) -> str:
        """The ACTIVE assignment JSON this relay should fence with.

        A NON-authority relay may not hold the record locally (51f5: relay_a,
        relay_b and relay_c fenced every legitimate owner because their local
        store was empty while relay_d, the authority, admitted them). The
        authority is asked over the VPC peer leg and its answer is mirror-
        installed (monotonic), cached per run for
        MESH_BACKBONE_EVL_ASSIGNMENT_TTL_S (30 s, negative answers too).
        Unreachable authority: the local view stands (identity era when
        empty) and is counted, never a refusal of the whole fleet."""
        def _local() -> str:
            try:
                active, _pending = self.store.load_assignments(run_id)
            except Exception:  # noqa: BLE001 - fence must not crash ingest
                active = None
            return active or ""

        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is not None and ro is not None:
            from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

            if dynamic_ownership_epochs_enabled(ro):
                # Dynamic ownership epochs are verified directly from etcd at the
                # request's store revision (_dyn_resolve_epoch_at_store_rev), never
                # mirrored through legacy OwnerAssignment rows.
                return ""

        if self.backbone_self == self._assignment_authority():
            return _local()
        cache = getattr(self, "_evl_assignment_cache", None)
        if cache is None:
            cache = self._evl_assignment_cache = {}
        try:
            ttl = float(os.environ.get("MESH_BACKBONE_EVL_ASSIGNMENT_TTL_S", "30") or 30)
        except ValueError:
            ttl = 30.0
        now = time.monotonic()
        checked = cache.get(run_id, 0.0)
        if now - checked >= ttl:
            # Refresh EVERY ttl, local record or not (Review urgent r1 #1: a
            # promotion must reach a mirror that already held the old
            # record). The answer is mirror-installed MONOTONICALLY and the
            # fence reads the reloaded DURABLE state below (#2: a swallowed
            # install failure never lets a remote string stand in).
            cache[run_id] = now
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            try:
                st = self._peer_stub(self._assignment_authority())
                remote = st.GetAssignment(
                    pb.AssignmentQuery(run_id=run_id), timeout=5.0
                )
                if remote.active_json or remote.pending_json:
                    self._mirror_assignment_state(
                        run_id, str(remote.active_json or ""),
                        str(remote.pending_json or ""),
                    )
                    self._holder_cache_invalidate(run_id)
                self._record("evl_assignment_resolved")
            except Exception:  # noqa: BLE001 - authority unreachable: local view stands
                self._record("evl_assignment_resolve_failures")
        return _local()

    def _evl_signed_run_owner(
        self, run_id: str, layer_index: int, expert_id: int
    ) -> tuple[bool, int | None]:
        """Resolve exact expert owner composer_id from the authenticated RunObject's signed owners.

        Returns ``(True, owner_composer_id)`` (or ``(True, None)`` for a frozen block) when the
        relay holds a matching signed native_initialization RunObject, so reserved non-owner
        learners inflating ``world_size`` never shift the per-key EVL ownership fence.
        Returns ``(False, None)`` for legacy/non-dyn runs without a signed RunObject.
        """
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        ro = getattr(dyn_rt, "ro", None) if dyn_rt is not None else None
        if not isinstance(ro, dict) or ro.get("run_id") != run_id:
            return False, None
        init = ro.get("native_initialization")
        geom = ro.get("geometry")
        if not isinstance(init, dict) or not isinstance(geom, dict):
            return False, None
        from mesh.control import open_admission as _OA
        if not _OA.is_enabled(ro) and not init.get("reserved"):
            return False, None
        owners = init.get("owners")
        if not owners:
            return False, None
        experts = int(geom.get("experts", 0) or 0)
        block_count = int(geom.get("B", 0) or 0)
        if experts <= 0 or block_count <= 0:
            return False, None
        block = (int(layer_index) * experts + int(expert_id)) % block_count
        pid_to_composer: dict[str, int] = {}
        block_to_pid: dict[int, str] = {}
        for row in owners:
            b = int(row["block"])
            pid = str(row["participant_id"])
            block_to_pid[b] = pid
            if pid not in pid_to_composer or b < pid_to_composer[pid]:
                pid_to_composer[pid] = b
        owner_pid = block_to_pid.get(block)
        if owner_pid is None:
            return True, None
        return True, int(pid_to_composer[owner_pid])

    def _evl_identity_owner_fence(
        self, run_id: str, composer_id: int, wire_key: str
    ) -> str:
        """Identity era (no ACTIVE assignment anywhere): the key's owner is
        physical_owner(expert_id, world_size) -- `_keyframe_put_fence` is
        open here (it only checks claimed term == 0), so the per-key check
        is done directly. '' = admitted. NEVER fails closed: a relay that
        does not know the roster (no Register seen, no
        MESH_BACKBONE_WORLD_SIZE pin) admits and counts -- refusing would
        stall every owner behind that relay (51f5 relay_a/relay_b/relay_c)."""
        if self._evl_resolve_assignment(run_id):
            return ""  # the assignment-era fence (_keyframe_put_fence) ran
        dyn_owner = self._dyn_ownership_key_owner(run_id, wire_key)
        if dyn_owner is not None:
            if dyn_owner < 0 or int(dyn_owner) != int(composer_id):
                # Retry once after invalidating cache in case an epoch just published.
                dyn_owner = self._dyn_ownership_key_owner(run_id, wire_key, force_refresh=True)
            if dyn_owner is not None and (dyn_owner < 0 or int(dyn_owner) != int(composer_id)):
                return "not_key_holder"
            return ""
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if match is None:
            return "malformed_wire_key"
        layer_index = int(match.group(1))
        expert_id = int(match.group(2))
        resolved, signed_owner = self._evl_signed_run_owner(run_id, layer_index, expert_id)
        if resolved:
            if signed_owner is None or signed_owner != int(composer_id):
                return "not_key_owner"
            return ""
        with self._runs_lock:
            state = self._runs.get(run_id)
        world_size = int(getattr(state, "world_size", 0) or 0) if state else 0
        if world_size <= 0:
            try:
                world_size = int(os.environ.get("MESH_BACKBONE_WORLD_SIZE", "0") or 0)
            except ValueError:
                world_size = 0
        if world_size <= 0:
            self._record("evl_fence_roster_unknown_admitted")
            return ""
        from mesh.runtime.active_assignment import physical_owner

        if int(
            physical_owner(
                expert_id,
                world_size,
                layer_index=layer_index,
            )
        ) != int(composer_id):
            return "not_key_owner"
        return ""

    def _evl_key_owner(self, run_id: str, wire_key: str) -> int | None:
        """Owner composer of ``wire_key`` under the active assignment (slot
        holder) or the identity mapping; None when unknowable."""
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if match is None:
            return None
        layer_index = int(match.group(1))
        expert_id = int(match.group(2))
        dyn_owner = self._dyn_ownership_key_owner(run_id, wire_key)
        if dyn_owner is not None:
            return None if dyn_owner < 0 else int(dyn_owner)
        active = self._evl_resolve_assignment(run_id)
        if active:
            try:
                import json as _json

                from mesh.runtime.owner_assignment import OwnerAssignment

                rec = OwnerAssignment.from_json_dict(_json.loads(active))
                slot = expert_id % int(rec.owner_modulus)
                return int(rec.holder_of(slot))
            except Exception:  # noqa: BLE001
                logger.exception("EVL key owner: assignment unparseable for %s", run_id)
                return None
        resolved, signed_owner = self._evl_signed_run_owner(run_id, layer_index, expert_id)
        if resolved:
            return signed_owner
        with self._runs_lock:
            state = self._runs.get(run_id)
        world_size = int(getattr(state, "world_size", 0) or 0) if state else 0
        if world_size <= 0:
            try:
                world_size = int(os.environ.get("MESH_BACKBONE_WORLD_SIZE", "0") or 0)
            except ValueError:
                world_size = 0
        if world_size <= 0:
            return None
        from mesh.runtime.active_assignment import physical_owner

        return int(physical_owner(expert_id, world_size, layer_index=layer_index))

    def _evl_on_quarantine(self, run_id: str, record: dict) -> None:
        """Alarm + owner repair hook invoked whenever an EVL row is quarantined."""
        self._record("evl_quarantine_alarms")
        wk = str(record.get("wire_key", ""))
        logger.warning(
            "EVL_QUARANTINE_ALARM run=%s key=%s lsn=%s v%s->v%s reason=%s err=%s",
            run_id, wk, record.get("lsn"), record.get("base_version"),
            record.get("new_version"), record.get("reason"), record.get("error"),
        )
        if wk:
            self._evl_on_gap(run_id, wk)

    def _evl_on_gap(self, run_id: str, wire_key: str) -> None:
        """Genesis gap self-heal (51f5): relay banks start EMPTY (wire-free
        genesis publishes nothing), so the first owner patch of every key
        parks for a base the relay never saw. Ask the key's owner for a
        keyframe through the mailbox lane -- the same `repair_request`
        item the trainer's A4 handler consumes (it mints a fenced repair
        keyframe -> PublishState -> the base-(-1) frame seeds the bank and
        the parked rows drain). ONE bounded scheduler thread (Review urgent
        r1 #5): parks enqueue (deduped per key), delivery failures retry
        with backoff, and the per-key cooldown
        (MESH_BACKBONE_EVL_GAP_REPAIR_COOLDOWN_S, 120 s) is charged only
        once a request was durably stored or relayed."""
        try:
            cooldown = float(
                os.environ.get("MESH_BACKBONE_EVL_GAP_REPAIR_COOLDOWN_S", "120") or 120
            )
        except ValueError:
            cooldown = 120.0
        lock = getattr(self, "_evl_gap_lock", None)
        if lock is None:
            lock = self._evl_gap_lock = threading.Lock()
        with lock:
            gate = getattr(self, "_evl_gap_gate", None)
            if gate is None:
                gate = self._evl_gap_gate = {}
            queue_ = getattr(self, "_evl_gap_queue", None)
            if queue_ is None:
                queue_ = self._evl_gap_queue = {}
                self._evl_gap_wake = threading.Event()
            now = time.monotonic()
            last = gate.get((run_id, wire_key))
            if last is not None and now - last < cooldown:
                self._record("evl_gap_repair_suppressed")
                return
            if (run_id, wire_key) not in queue_:
                queue_[(run_id, wire_key)] = (now, 0)   # (due, attempts)
                self._record("evl_gap_repair_queued")
            worker = getattr(self, "_evl_gap_thread", None)
            if worker is None or not worker.is_alive():
                worker = self._evl_gap_thread = _mesh_threads.Thread(
                    target=self._evl_gap_repair_loop, name="backbone-evl-gap-repair",
                    daemon=True,
                )
                worker.start()
            self._evl_gap_wake.set()

    def _evl_gap_repair_loop(self) -> None:
        lock = self._evl_gap_lock
        max_attempts = int(os.environ.get("MESH_BACKBONE_EVL_GAP_REPAIR_ATTEMPTS", "12") or 12)
        while not self._stop.is_set():
            now = time.monotonic()
            due = []
            with lock:
                queue_ = self._evl_gap_queue
                for item, (when, attempts) in list(queue_.items()):
                    if when <= now:
                        due.append((item, attempts))
                wait = min([w for (w, _a) in queue_.values()], default=now + 5.0) - now
            for (run_id, wire_key), attempts in due:
                if self._stop.is_set():
                    return
                ok = False
                try:
                    ok = self._evl_send_repair_request(run_id, wire_key)
                except Exception:  # noqa: BLE001 - scheduler must survive
                    self._record("evl_gap_repair_errors")
                    logger.exception("EVL gap repair request for %s failed", wire_key)
                with lock:
                    if ok:
                        self._evl_gap_gate[(run_id, wire_key)] = time.monotonic()
                        self._evl_gap_queue.pop((run_id, wire_key), None)
                    elif attempts + 1 >= max_attempts:
                        self._evl_gap_queue.pop((run_id, wire_key), None)
                        self._record("evl_gap_repair_abandoned")
                    else:
                        backoff = min(60.0, 2.0 ** (attempts + 1))
                        self._evl_gap_queue[(run_id, wire_key)] = (time.monotonic() + backoff, attempts + 1)
                        self._record("evl_gap_repair_retries")
            self._evl_gap_wake.wait(timeout=max(0.05, min(wait, 5.0)))
            self._evl_gap_wake.clear()

    def _evl_send_repair_request(self, run_id: str, wire_key: str) -> bool:
        """Deliver ONE repair_request to the key's owner mailbox (local
        store, or the owner's region relay when mail is region-homed).
        True only when it was durably stored / acked -- the scheduler
        charges the cooldown on that."""
        from mesh.runtime.backbone.expert_log import EVL_JOURNAL_CID

        owner = self._evl_key_owner(run_id, wire_key)
        if owner is None:
            self._record("evl_gap_repair_owner_unknown")
            return False
        try:
            state = self._run(run_id)
        except Exception:  # noqa: BLE001 - stale generation: nothing to repair
            return True
        import json as _json

        payload = _json.dumps(
            {"wire_key": str(wire_key), "requester": 0}, sort_keys=True,
        ).encode()
        header = pb.Header(
            run_id=run_id, composer_id=int(EVL_JOURNAL_CID),
            dest_composer=int(owner), kind="repair_request",
            idempotency_key=f"evl-gap:{wire_key}:{int(time.time())}",
            total_bytes=len(payload),
        )
        with state.lock:
            member = state.members.get(int(owner))
        # Owner-region mailbox homes: the owner Polls its REGION relay, so a
        # request parked only here (the EVL relay) would never be read.
        # Forward first; park locally only when this relay IS the home or
        # the forward failed (planehome review D6: a copy nobody polls is
        # dead weight in the trimmed mailbox).
        home = self._mailbox_home_region(state, int(owner), member=member)
        forwarded = False
        if home is not None and home != self.region:
            ack = self._relay(header, payload, home)
            if not ack.accepted:
                self._record("evl_gap_repair_relay_refused")
            else:
                self._record("evl_gap_repair_home_forwarded")
                forwarded = True
        if not forwarded:
            # Park a copy in the local mailbox: an owner polls exactly the
            # relay it dialed (INV-2), which is the relay that ingested its
            # gapped row. Legacy (non plane-home) launches additionally
            # relay to the member's registered region; with the dest-split
            # convention every trainer registers as "relay_d", so that copy
            # alone lands in a mailbox nobody polls (EVL fleet soak
            # 2026-09-05: 512 keys parked forever, 0 keyframes pumped).
            # The owner dedups repair requests at adoption; 44 bytes.
            self._store_mailbox_item(
                state, int(owner), header, payload,
                idem_key=header.idempotency_key,
            )
        if (
            member is not None
            and len(self.backbones) > 1
            and not self._plane_home_mailbox()
            and member.region != self.region
        ):
            ack = self._relay(header, payload, member.region)
            if not ack.accepted:
                self._record("evl_gap_repair_relay_refused")
        self._record("evl_gap_repair_requests")
        logger.warning(
            "EVL gap: %s/%s asked owner composer %d for a keyframe",
            run_id, wire_key, int(owner),
        )
        return True

    def _evl_fence_frames(
        self,
        run_id: str,
        composer_id,
        frames,
        *,
        auth_raw: bytes | None = None,
        raw_payload: bytes | None = None,
        out_reasons: list[str] | None = None,
    ) -> list:
        """Per-KEY ownership fence for every frame entering the log (Review
        EVL r1 P0): the B5 header fence only proves the publisher is SOME
        holder; the log must refuse a frame whose key the publisher does
        not hold or whose claimed term is not the slot's -- the exact
        predicate PutKeyframeHead and passive head capture apply
        (`_keyframe_put_fence`). Peer-relay pulls (EVL_JOURNAL_CID) carry
        frames the peer already fenced and are not re-fenced here."""
        from mesh.runtime.backbone.store import keyframe_head_fields_from_frame

        if self.store is None:
            return list(frames)
        if int(composer_id) >= _COORDINATION_CID_BASE:
            # The anti-entropy sentinel (EVL_JOURNAL_CID) and supervisor
            # ids never publish through ingress: a public caller stamping
            # the sentinel would otherwise bypass every ownership fence
            # (Review EVL r3 P0). Peer pulls append to the log directly.
            self._record("evl_ingest_fenced_sentinel_composer")
            return []
        # A non-authority relay fences with the authority's assignment,
        # mirrored locally first (51f5: the fence otherwise ran identity
        # math against a promoted roster and refused every owner).
        self._evl_resolve_assignment(run_id)
        admitted = []
        for frame in frames:
            fields = keyframe_head_fields_from_frame(
                frame, verify_nested_decode=False
            )
            if fields is None or str(fields.get("run_id")) != str(run_id):
                # Let the log refuse these itself with the precise reason
                # ("unparseable" / "run_mismatch"); the fence only decides
                # OWNERSHIP of a well-formed same-run frame.
                admitted.append(frame)
                continue
            verified_meta: dict | None = None
            _oh_fence = None
            try:
                _oh_fence = self._owner_host_publish_fence(
                    run_id, int(composer_id), fields,
                    payload=(raw_payload if raw_payload is not None else frame),
                    auth_raw=auth_raw,
                )
            except Exception:  # noqa: BLE001 - fence must not crash ingest
                logger.exception("owner host publish fence failed; frame refused")
                _oh_fence = "fence_error"
            if _oh_fence is not None:
                if _oh_fence:
                    self._record("evl_ingest_fenced")
                    self._record(f"evl_ingest_fenced_owner_host_{_oh_fence}")
                    if out_reasons is not None:
                        out_reasons.append(str(_oh_fence))
                    continue
                admitted.append(frame)
                continue
            try:
                out_meta: dict = {}
                fenced = self._keyframe_put_fence(
                    run_id,
                    int(composer_id),
                    fields,
                    payload=(raw_payload if raw_payload is not None else frame),
                    auth_raw=auth_raw,
                    channel="evl-state",
                    out_verified=out_meta,
                )
                if not fenced:
                    fenced = self._evl_identity_owner_fence(
                        run_id, int(composer_id), str(fields["wire_key"])
                    )
                if not fenced and out_meta:
                    verified_meta = out_meta
            except Exception:  # noqa: BLE001 - fence must not crash ingest
                logger.exception("EVL ingest fence failed; frame refused")
                fenced = "fence_error"
            if fenced:
                self._record("evl_ingest_fenced")
                self._record(f"evl_ingest_fenced_{fenced}")
                if out_reasons is not None:
                    out_reasons.append(str(fenced))
                continue
            if verified_meta is not None:
                self._record_verified_evl_writer(run_id, fields, verified_meta)
            admitted.append(frame)
        return admitted

    def _accept_head_restatement(self, header, payload: bytes, auth_raw: bytes | None, *, relayed: bool):
        """Trusted owner hosting: keep the statements with which a slot's CURRENT holder states
        again, at its current term, versions the previous holder wrote (see
        ``expert_owner_hosts.restate_version_head``).  Refused for anyone else (the call is signed
        like a publication: the holder's writer statement over these bytes, checked against the
        map read from the control store now).  A statement is kept only for the version this
        relay's log has as the expert's newest, and only when it says what the kept statement of
        that version says; no frame is read or written.  Bounded: one call carries at most
        ``HEAD_RESTATE_MAX_HEADS`` statements, a slot makes at most ``HEAD_RESTATE_CALLS_PER_MINUTE``
        calls a minute, and a head already stated at the current term costs no write."""
        from mesh.runtime import expert_owner_hosts as _OH
        from mesh.runtime.backbone import evl_writer_statements as _EWS

        run_id = str(header.run_id)
        view = self._owner_host_view(run_id)
        if view is None or self.store is None:
            self._record("evl_publish_refused_kind")
            return pb.DeliverAck(accepted=False, error=f"evl_unsupported_kind:{header.kind}")
        slot = int(header.composer_id)
        if not 0 <= slot < int(view.slots):
            self._record("evl_head_restate_refused")
            return pb.DeliverAck(accepted=False, error="evl_fenced:not_key_slot")
        if len(payload) > int(_OH.HEAD_RESTATE_MAX_BYTES):
            self._record("evl_head_restate_refused")
            return pb.DeliverAck(accepted=False, error="payload_oversized:head_restatement")
        holder, term = view.current(force=True).holder(slot)
        why = _OH.verify_writer_auth(auth_raw, run_id=run_id, slot=slot, payload=payload, holder=holder, term=term)
        if why:
            self._record("evl_head_restate_refused")
            self._record(f"evl_ingest_fenced_owner_host_{why}")
            return pb.DeliverAck(accepted=False, error=f"evl_fenced:{why}: only the slot's holder restates its heads")
        now = time.monotonic()
        with self._runs_lock:
            calls = getattr(self, "_head_restate_calls", None)
            if calls is None:
                calls = self._head_restate_calls = {}
            recent = [t for t in calls.get((run_id, slot), ()) if now - t < 60.0]
            over = len(recent) >= int(_OH.HEAD_RESTATE_CALLS_PER_MINUTE)
            if not over:
                recent.append(now)
            calls[(run_id, slot)] = recent
        if over:
            self._record("evl_head_restate_rate_limited")
            return pb.DeliverAck(accepted=False, error="evl_append_failed: head restatement rate, retry later")
        heads = _OH.unpack_head_restatements(payload)
        log = self._evl_for(run_id)
        raw_map = bytes(view.raw() or b"")
        if heads is None or log is None or not raw_map:
            self._record("evl_head_restate_refused")
            return pb.DeliverAck(accepted=False, error="evl_refused:malformed_head_restatement")
        tail = log.tail() or {}
        kept = same = 0
        refused: dict[str, int] = {}
        for head in heads:
            body = _OH.version_head_body(head)
            if body is None:
                refused["malformed_restatement"] = refused.get("malformed_restatement", 0) + 1
                continue
            wk, ver, cks = str(body["wire_key"]), int(body["new_version"]), str(body["new_checksum"])
            at = tail.get(wk)
            if at is None or int(at[0]) != ver or str(at[1] or "") != cks:
                refused["not_the_newest_version"] = refused.get("not_the_newest_version", 0) + 1
                continue
            try:
                prior = self.store.evl_writer_stmt_get(run_id, wk, ver, cks)
            except Exception:  # noqa: BLE001
                prior = None
            why = _OH.verify_head_restatement(
                head, prior[0] if prior is not None else None, run_id=run_id, slots=int(view.slots), slot=slot,
                holder=holder, term=term)
            if why == "same":
                same += 1
                continue
            if why:
                refused[why] = refused.get(why, 0) + 1
                continue
            try:
                self.store.evl_writer_stmt_put(run_id, wk, ver, cks, bytes(head), _EWS.map_sha(raw_map), raw_map)
                kept += 1
            except Exception:  # noqa: BLE001
                refused["store_error"] = refused.get("store_error", 0) + 1
        if kept:
            self._record("evl_head_restatements_kept", float(kept))
        if same:
            self._record("evl_head_restatements_already_kept", float(same))
        for reason, n in refused.items():
            self._record("evl_head_restatements_refused", float(n))
            self._record(f"evl_head_restatements_refused_{reason}", float(n))
        if kept and not relayed and len(self.backbones) > 1:
            self._evl_forward(header, payload, ())
        if refused:
            detail = ",".join(f"{k}={v}" for k, v in sorted(refused.items()))
            return pb.DeliverAck(accepted=False, sequence=int(kept),
                                 error=f"evl_refused:head_restatement kept={kept} same={same} refused:{detail}"[:240])
        return pb.DeliverAck(accepted=True, sequence=int(kept), duplicate=(kept == 0))

    def _relayed_state_fenced_by_writer_epoch(self, header) -> bool:
        """A replication leg into the version log on a relay that serves learners
        (or whose run is open to the public), in a run that seals dynamic ownership
        epochs and no owner hosting: the leg
        carries the writer's statement of that scheme and is fenced with it, as the
        publication was (a relay's word is no author)."""
        if self._evidence_guard() is None and not self._public_run_sealed():
            return False
        try:
            _rt, _ro = self._dyn_relay_runtime_for_run(str(header.run_id))
            from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_en

            return _rt is not None and _ro is not None and bool(_dyn_en(_ro))
        except Exception:  # noqa: BLE001
            return False

    def _state_publish_fence(self, header, *, note_progress: bool = True):
        """B5 TERM FENCE (ownership-bearing ingress): expert STATE
        publications are owner-only; under an active assignment a
        composer that is not a CURRENT slot holder is a fenced zombie
        (a rebooted dead owner must not re-publish). Terminal refusal --
        the sender's client treats deliver-refused as non-retryable for
        these kinds. Shared by Deliver/RelayDeliver and PublishState.
        Returns the refusal ack, or None when the header may proceed."""
        # R2 lane fence (every kind, evidence included): a PENDING-fenced or
        # promotion-retired composer writes nothing into the expert plane.
        _fence = self._lane_fence_composer(header.run_id, int(header.composer_id))
        if _fence == "lane_fence_unavailable":
            # transient (relay-side fence churn): the sender retries, never a terminal refusal
            return pb.DeliverAck(accepted=False, error=f"lane_fence_unavailable: composer {header.composer_id} (retry)")
        if _fence:
            self._record("state_publish_lane_fenced")
            return pb.DeliverAck(
                accepted=False,
                error=(
                    f"ownership_fenced: composer {header.composer_id} is "
                    "fenced (pending retirement/remap or retired)"
                ),
            )
        if str(header.kind) not in _STATE_KINDS:
            if note_progress:
                self._note_progress(header.run_id, int(header.node_id), "expert_mail")
            return None
        self._note_progress(header.run_id, int(header.node_id), "expert_state")
        _holders = self._holder_composers(header.run_id)
        if _holders is not None and int(header.composer_id) not in _holders:
            self._record("state_publish_fenced")
            return pb.DeliverAck(
                accepted=False,
                error=(
                    f"ownership_fenced: composer {header.composer_id} "
                    "is not a current slot holder"
                ),
            )
        _pfenced = self._pending_fenced_composers(header.run_id)
        if _pfenced and int(header.composer_id) in _pfenced:
            # B5 step-1 relay fence (pending window): the slot is
            # mid-promotion; its OLD holder is escrow-only until the
            # CAS resolves.
            self._record("state_publish_fenced_pending")
            return pb.DeliverAck(
                accepted=False,
                error=(
                    "ownership_fenced_pending: composer "
                    f"{header.composer_id} is the outgoing holder of "
                    "a slot with a pending promotion"
                ),
            )
        return None

    def _accept_evl_publish(
        self,
        state,
        header,
        payload: bytes,
        *,
        relayed: bool,
        auth_raw: bytes | None = None,
    ):
        """One publication into the log: the owner's PublishState (relayed
        False -> replicate to every peer) or a peer's forward (relayed True
        -> local append only). No mailbox rows, no fan-out, ever."""
        if self.store is None or not self._evl_enabled():
            self._record("evl_publish_refused_disabled")
            return pb.DeliverAck(
                accepted=False,
                error="evl_disabled: set MESH_BACKBONE_EVL=1 on the relay",
            )
        kind = str(header.kind)
        if kind == _HEAD_RESTATE_KIND and relayed and self._owner_host_view(str(header.run_id)) is not None:
            # a peer relay's forward of a restatement it kept: checked here as the first relay did
            return self._accept_head_restatement(
                header, payload, (bytes(getattr(header, "signed_rpc_auth", b"") or b"") or auth_raw), relayed=True)
        if kind == "state_batch":
            try:
                from mesh.runtime.federated_relora_state_batch import (
                    unpack_state_batch,
                )

                frames = [bytes(frame) for _idem, frame in unpack_state_batch(payload)]
            except Exception as exc:  # noqa: BLE001
                self._record("state_batch_unpack_failures")
                # Fixed code, never exception text (Review r7): the forwarder
                # scans NACK text for transient markers.
                return pb.DeliverAck(
                    accepted=False,
                    error=f"state_batch_unpack_failed: {type(exc).__name__}",
                )
        elif kind in _STATE_FRAME_KINDS:
            frames = [bytes(payload)]
        else:
            self._record("evl_publish_refused_kind")
            return pb.DeliverAck(
                accepted=False, error=f"evl_unsupported_kind:{kind}"
            )
        log = self._evl_for(header.run_id)
        if log is None:
            return pb.DeliverAck(accepted=False, error="evl_unavailable")
        if int(header.composer_id) >= _COORDINATION_CID_BASE:
            # Sentinel / coordination ids never publish state, relayed or
            # not (Review urgent r1 #4): peer pulls append to the log
            # directly, so a RelayDeliver carrying the sentinel is forged.
            self._record("evl_publish_refused_sentinel")
            return pb.DeliverAck(accepted=False, error="evl_fenced: sentinel composer")
        offered = len(frames)
        fence_reasons: list[str] = []
        if not relayed:
            # Ingress from an owner: per-key ownership fence. A RELAYED
            # copy arrives over the VPC peer leg from a relay that already
            # fenced the original publication (and whose roster view may
            # differ from ours); re-fencing it here would refuse legitimate
            # replication on a relay that never saw that run's Register.
            frames = self._evl_fence_frames(
                header.run_id,
                header.composer_id,
                frames,
                auth_raw=auth_raw,
                raw_payload=payload,
                out_reasons=fence_reasons,
            )
        elif self._owner_host_view(str(header.run_id)) is not None or self._relayed_state_fenced_by_writer_epoch(header):
            # Under trusted owner hosting a relayed copy carries the slot
            # holder's signed statement in its header, so a peer checks it as
            # the first relay did: the relay-to-relay call is reachable by
            # any client and is no proof by itself.
            frames = self._evl_fence_frames(
                header.run_id,
                header.composer_id,
                frames,
                auth_raw=(bytes(getattr(header, "signed_rpc_auth", b"") or b"") or auth_raw),
                raw_payload=payload,
                out_reasons=fence_reasons,
            )
            self._record("evl_publications_relayed_owner_host_fenced")
        else:
            self._record("evl_publications_relayed_unfenced")
        if not frames:
            self._record("evl_publish_fenced")
            reason_tag = f":{fence_reasons[0]}" if fence_reasons else ""
            return pb.DeliverAck(
                accepted=False,
                error=f"evl_fenced{reason_tag}: {offered} frame(s) refused by the per-key ownership fence",
            )
        try:
            results = list(
                log.append_many(frames, composer_id=int(header.composer_id))
                or ()
            )
        except Exception as exc:  # noqa: BLE001
            self._record("evl_ingest_errors")
            self._evl_warn("evl_publish", "expert version log publish failed for %s", header.run_id)
            # Exception CLASS only, never its text (Review r6): free text
            # holding a terminal marker ("term_regression", ...) would make
            # the owner read this retryable refusal as terminal.
            return pb.DeliverAck(
                accepted=False, error=f"evl_append_failed: {type(exc).__name__}"
            )
        # Hydration heads (start017 drill, 2026-09-07): the owner publish
        # lane is THE production path for keyframes, yet only the legacy
        # Deliver legs ever reached the passive head capture -- relays
        # served an empty keyframe_heads table and every promotion aborted
        # on catalog coverage while the expert log held all 4096 keyframes.
        # Capture after the per-key fence, for the owner's ingress and for
        # the peer-relayed copy alike (each relay serves heads; the
        # adopter/joiner listing tolerates a relay without them), and ONLY
        # for frames the log admitted or holds as an exact duplicate: a
        # refused publish (ingest_busy, term regression, ...) must not
        # advance the durable join state. A relay catch-up leg
        # ("evl-resync:", evl_forward.py) carries relay-built absolutes,
        # not owner keyframes: log rows only, like an anti-entropy pull.
        # The capture applies its own fence and never fails a publish.
        admitted_frames = [
            frame for frame, res in zip(frames, results)
            if res[0] or str(res[2]) == "duplicate"
        ]
        _ws_view = self._owner_host_view(str(header.run_id)) if admitted_frames else None
        if _ws_view is not None:
            # Trusted owner hosting: keep the host's statement of what this version is, for
            # the learners (they are served frames this relay builds and check them against it).
            from mesh.runtime.backbone import evl_writer_statements as _EWS

            _EWS.capture(
                self.store, _ws_view, str(header.run_id),
                (bytes(getattr(header, "signed_rpc_auth", b"") or b"") or auth_raw),
                admitted_frames, self._record,
            )
        if admitted_frames and not (
            relayed and str(header.idempotency_key).startswith("evl-resync:")
        ):
            try:
                _dyn_already_verified = False
                if not relayed:
                    _rt_cap, _ro_cap = self._dyn_relay_runtime_for_run(header.run_id)
                    if _rt_cap is not None and _ro_cap is not None:
                        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_ep_cap

                        _dyn_already_verified = bool(_dyn_ep_cap(_ro_cap))
                self._capture_keyframe_heads(
                    header.run_id,
                    header.composer_id,
                    admitted_frames,
                    already_verified=_dyn_already_verified,
                )
            except Exception:  # noqa: BLE001 - head capture must never fail a publish
                self._record("keyframe_head_capture_errors")
        self._evl_count_results(results)
        appended = [res for res in results if res[0]]
        reasons = sorted({_evl_reason_code(res[2]) for res in results if not res[0]})
        # A batch is acked only with a complete per-frame disposition
        # (Review r3/r4 P1): frames append one by one, so one can commit (or
        # be refused with a verdict) while another times out or fails its
        # commit. Acking that batch -- or refusing it with a verdict that
        # the sender treats as terminal -- would settle it on the sender (an
        # owner's publish, or a peer's catch-up leg) and lose the failed
        # frame. Refuse RETRYABLY instead (the "evl_append_failed" marker is
        # transient on both the relay forward path and the owner client);
        # the retry re-sends the whole batch and the settled frames come
        # back as duplicates / the same verdict. Verdicts about a frame
        # (duplicate, term regression, ...) are final and never trigger a
        # retry; an all-transient refusal (e.g. the exact ingest_busy
        # backpressure) keeps its own reason string below.
        unsettled = sorted({
            _evl_reason_code(res[2]) for res in results
            if not res[0] and _evl_reason_code(res[2]) not in _EVL_FINAL_APPEND_REASONS
        })
        partial_refusal = None
        # Every non-final outcome gets the explicitly retryable marker --
        # mixed batches AND all-transient ones (Review r7: an all-"error"
        # batch returned "evl_refused:error", which classify_relay_nack
        # reads as terminal). The one exception is the exact all-ingest_busy
        # refusal, which owners handle as backpressure (its own budget).
        if unsettled and (appended or set(reasons) - set(unsettled) or reasons != ["ingest_busy"]):
            self._record("evl_publish_partial_refused")
            partial_refusal = pb.DeliverAck(
                accepted=False,
                error=(
                    f"evl_append_failed: partial batch, {len(appended)}/{offered} "
                    f"committed; retry: {','.join(unsettled)[:200]}"
                ),
            )
            if not appended:
                return partial_refusal
        if not appended:
            if reasons == ["duplicate"]:
                # Exact retry (response lost): SUCCESS with the duplicate
                # disposition, never a refusal -- and nothing to forward,
                # the first copy already went. Sequence = the standing
                # row's lsn when the log hands it back.
                self._record("evl_publish_duplicates")
                standing = [
                    res[1] for res in results
                    if res[1] is not None and getattr(res[1], "lsn", None)
                ]
                return pb.DeliverAck(
                    accepted=True, duplicate=True,
                    sequence=int(
                        standing[0].lsn if standing else (log.last_lsn() or 0)
                    ),
                )
            return pb.DeliverAck(
                accepted=False,
                error="evl_refused:" + (",".join(reasons) or "empty"),
            )
        sequence = int(getattr(appended[0][1], "lsn", 0) or 0)
        self._record(
            "evl_publications_relayed" if relayed else "evl_publications"
        )
        if not relayed and len(self.backbones) > 1:
            if len(frames) == offered and kind != "state_batch":
                self._evl_forward(header, payload, [res[1] for res in results])
            else:
                # Never forward what this relay did not admit (Review urgent
                # r1 #3: peers do not re-fence relayed copies): a partially
                # fenced container is re-shipped frame by frame, kind by
                # manifest, admitted frames only.
                from mesh.runtime.backbone.store import keyframe_head_fields_from_frame

                for frame, res in zip(frames, results):
                    if not res[0]:
                        # Only frames THIS log appended (Review r4 P1): a
                        # refused frame (term regression, commit failure)
                        # must not reach a peer that would admit it; an
                        # exact duplicate already went with its first copy
                        # (the single-frame rule above).
                        continue
                    fields = keyframe_head_fields_from_frame(frame, verify_nested_decode=False)
                    fkind = "state_keyframe" if fields and fields.get("kind") == "keyframe" else "state"
                    hdr = pb.Header()
                    hdr.CopyFrom(header)
                    hdr.kind = fkind
                    hdr.total_bytes = len(frame)
                    hdr.idempotency_key = f"{header.idempotency_key}:{hashlib.sha256(frame).hexdigest()[:16]}"
                    self._evl_forward(hdr, frame, [res[1]])
                self._record("evl_publish_forwarded_per_frame")
        if partial_refusal is not None:
            return partial_refusal
        return pb.DeliverAck(accepted=True, sequence=sequence)

    def _evl_forward(self, header, payload: bytes, entries=()) -> None:
        """Replicate one accepted publication to every peer relay over the
        RelayDeliver leg (dest = the EVL sentinel), through each peer's own
        outbox (evl_forward.py): FIFO per key, one in-flight leg per
        (peer, key), transport failures and transient refusals retried in
        order with backoff; a peer's NACK is its verdict (fenced/stale/
        disabled) and is counted, not retried -- anti-entropy reconciles
        whatever is legitimately missing. ``entries`` = the log rows the
        payload carries (their wire keys order the legs)."""
        from mesh.runtime.backbone.evl_forward import EvlLeg

        hdr = pb.Header()
        hdr.CopyFrom(header)
        hdr.dest_composer = _EVL_PUBLISH_SLOT
        run_id = str(header.run_id)
        rows = [e for e in entries if e is not None]
        keys = frozenset((run_id, str(e.wire_key)) for e in rows)
        version = max((int(e.new_version) for e in rows), default=-1)
        keyframe = len(rows) == 1 and str(rows[0].kind) == "keyframe"
        # ASYNC (51f5 census burst): the handler thread never dials a peer.
        for endpoint in list(self.peers):
            outbox = self._evl_peer_outbox(endpoint)
            if outbox is not None:
                outbox.push(EvlLeg(
                    run_id=run_id, hdr=hdr, payload=payload, keys=keys,
                    version=version, keyframe=keyframe,
                ))

    def _evl_peer_outbox(self, endpoint: str):
        """The peer's forward outbox, built on first use; None once stopped."""
        from mesh.runtime.backbone.evl_forward import EvlPeerOutbox

        with self._evl_outbox_lock:
            outbox = self._evl_outboxes.get(endpoint)
            if outbox is None and not self._stop.is_set():

                def env(name, default, cast=int):
                    try:
                        return cast(os.environ.get(name, "") or default)
                    except ValueError:
                        return cast(default)

                outbox = self._evl_outboxes[endpoint] = EvlPeerOutbox(
                    endpoint,
                    send=lambda leg, ep=endpoint: self._evl_forward_once(
                        leg.hdr, leg.payload, ep
                    ),
                    resync=self._evl_resync_payload,
                    record=self._record,
                    # Per PEER: a jammed peer no longer eats the others' senders.
                    workers=env("MESH_BACKBONE_EVL_FORWARD_WORKERS", 8),
                    max_legs=env("MESH_BACKBONE_EVL_OUTBOX_MAX", 8192),
                    max_bytes=env("MESH_BACKBONE_EVL_OUTBOX_MAX_BYTES", 1 << 30),
                    max_attempts=env("MESH_BACKBONE_EVL_FORWARD_MAX_ATTEMPTS", 20),
                    backoff_base_s=env("MESH_BACKBONE_EVL_FORWARD_BACKOFF_S", 1.0, float),
                    resync_batch=env("MESH_BACKBONE_EVL_RESYNC_BATCH", 8),
                )
            return outbox

    def _evl_outbox_depth(self) -> int:
        """Forward legs queued or in flight, all peers."""
        with self._evl_outbox_lock:
            outboxes = list(self._evl_outboxes.values())
        return sum(outbox.depth() for outbox in outboxes)

    def _evl_outbox_gauges(self) -> dict:
        """Health gauges: ``evl_outbox_<gauge>.<peer>`` plus fleet totals
        (depth/inflight/bytes/needs_resync summed, oldest_age_s max)."""
        with self._evl_outbox_lock:
            outboxes = dict(self._evl_outboxes)
        out: dict = {}
        for endpoint, outbox in sorted(outboxes.items()):
            for name, value in outbox.snapshot().items():
                out[f"evl_outbox_{name}.{endpoint}"] = value
                total = f"evl_outbox_{name}"
                if name in ("oldest_age_s", "backoff_s"):
                    out[total] = max(out.get(total, 0.0), value)
                else:
                    out[total] = out.get(total, 0.0) + value
        return out

    def _evl_slot_gauges(self) -> dict[str, float]:
        """Aggregate EVL slot memory, pin, hydration, and quarantine gauges for Health."""
        with self._evl_lock:
            logs = list(self._evl.values())
        if not logs:
            return {}
        out: dict[str, float] = {
            "evl_slot_keys": 0.0,
            "evl_slot_resident_keys": 0.0,
            "evl_slot_tensor_bytes": 0.0,
            "evl_slot_pinned_keys": 0.0,
            "evl_slot_pinned_total": 0.0,
            "evl_hydration_inflight_bytes": 0.0,
            "evl_hydration_inflight_peak_bytes": 0.0,
            "evl_quarantined_rows": 0.0,
        }
        for log in logs:
            st = log.slot_memory_stats()
            out["evl_slot_keys"] += float(st.get("keys") or 0)
            out["evl_slot_resident_keys"] += float(st.get("resident_keys") or 0)
            out["evl_slot_tensor_bytes"] += float(st.get("resident_bytes") or 0)
            out["evl_slot_pinned_keys"] += float(st.get("pinned_keys") or 0)
            out["evl_slot_pinned_total"] += float(st.get("pinned_total") or 0)
            out["evl_hydration_inflight_bytes"] += float(st.get("hydration_inflight_bytes") or 0)
            out["evl_hydration_inflight_peak_bytes"] = max(
                out["evl_hydration_inflight_peak_bytes"],
                float(st.get("hydration_inflight_peak_bytes") or 0),
            )
            out["evl_quarantined_rows"] += float(len(log.quarantined_rows()))
        return out

    def _evl_resync_payload(self, run_id: str, hdr, wire_keys):
        """Targeted catch-up for keys a peer's outbox could not hold: this
        relay's CURRENT absolute for each key (``plan`` with no base -- the
        consumer's own no-base path), packed as one relayed state_batch.
        Returns (built, pending): built = (header, payload) or None;
        pending = keys this attempt could not cover (applier behind, plan
        truncated, absolute not encodable now, key parked behind a gap) --
        the outbox retries them. A key the log does not hold at all and
        that is not pending is established absent."""
        from mesh.runtime.federated_relora_state_batch import pack_state_batch

        wanted = {str(k) for k in wire_keys}
        log = self._evl_for(run_id)
        if log is None:
            return None, wanted
        wait_applied = getattr(log, "wait_applied", None)
        if wait_applied is not None and not wait_applied(int(log.last_lsn() or 0), 2.0):
            # Plan serves APPLIED state: rows already logged have not
            # reached the bank, so an absent/older slot proves nothing.
            self._record("evl_outbox_resync_apply_lag")
            return None, wanted
        items, truncated = log.plan([(k, -1, "") for k in sorted(wanted)])
        frames = []
        included = set()
        for item in items:
            key = str(item.wire_key)
            if key in wanted and key not in included and item.payload:
                frames.append((f"evl-resync:{key}:{int(item.new_version)}", bytes(item.payload)))
                included.add(key)
        missing = wanted - included
        held = set((log.tail() or {}).keys())
        gapped_keys = getattr(log, "gapped_keys", None)
        gapped = set(gapped_keys() or ()) if gapped_keys is not None else set()
        pending = {
            k for k in missing if truncated or k in held or k in gapped
        }
        if not frames:
            return None, pending
        payload = pack_state_batch(frames)
        out = pb.Header()
        out.CopyFrom(hdr)
        out.kind = "state_batch"
        out.dest_composer = _EVL_PUBLISH_SLOT
        out.total_bytes = len(payload)
        out.idempotency_key = f"evl-resync:{hashlib.sha256(payload).hexdigest()[:16]}"
        return (out, payload), pending

    @staticmethod
    def _evl_forward_timeout_s() -> float:
        try:
            return float(
                os.environ.get("MESH_BACKBONE_EVL_FORWARD_TIMEOUT_S", "15")
                or 15.0
            )
        except ValueError:
            return 15.0

    def _evl_forward_once(self, hdr, payload: bytes, endpoint: str) -> bool:
        """True = the leg SETTLED (accepted or terminally refused);
        False = transport failure, retry later."""
        grpc_only = os.environ.get(
            "MESH_BACKBONE_EVL_FORWARD_GRPC_ONLY", "1"
        ) != "0"
        try:
            ack = self._relay_to(
                hdr, payload, endpoint,
                timeout=self._evl_forward_timeout_s(), grpc_only=grpc_only,
                lane="evl",
            )
        except Exception as exc:  # noqa: BLE001 - peer down / deadline
            # A permanent gRPC status is the peer's VERDICT (stale generation,
            # malformed leg, auth): settle the leg, never retry it forever
            # and back off the whole peer (Review r8). Transport, deadline and
            # overload statuses stay retryable.
            code = getattr(exc, "code", None)
            try:
                status = code() if callable(code) else None
            except Exception:  # noqa: BLE001
                status = None
            if status is not None and status in _EVL_FORWARD_PERMANENT_STATUSES:
                self._record("evl_peer_forward_refused")
                logger.warning(
                    "evl forward to %s permanently refused: %s", endpoint, status,
                )
                return True
            self._record("evl_peer_forward_failures")
            self._evl_warn(
                f"evl_forward:{endpoint}",
                "evl forward to %s failed (queued for retry)", endpoint,
            )
            return False
        if ack.accepted:
            self._record("evl_peer_forwarded")
            return True
        error = str(ack.error or "")
        # A refusal is the peer's VERDICT only when it is about the frame
        # (fenced / stale / term regression / lane disabled). A refusal
        # caused by the peer's own ingest (commit_failed, append timeout,
        # log unavailable) is transient: 51f5 dropped replication rows on
        # relay_b/relay_c this way ("evl_refused:commit_failed:OperationalError
        # ('cannot start a transaction within a transaction')") and the
        # consumers behind those relays starved. Retry those through the
        # outbox exactly like a transport failure.
        if any(
            marker in error
            for marker in (
                # Actual producers (Review restart review 2026-09-03):
                # expert_log.append -> "commit_timeout"; the writer ->
                # "commit_failed:<exc>"; the handler -> "evl_unavailable"
                # (lane off / log not open) and "evl_append_failed: <exc>".
                "commit_failed", "commit_timeout", "evl_unavailable",
                "evl_append_failed", "append_timeout", "append timeout",
                "log_unavailable", "ingest_busy",
            )
        ):
            self._record("evl_peer_forward_transient_refusals")
            self._evl_warn(
                f"evl_forward_transient:{endpoint}",
                "evl forward to %s refused transiently (queued for retry): %s",
                endpoint, error[:160],
            )
            return False
        self._record("evl_peer_forward_refused")
        logger.warning("evl forward to %s refused: %s", endpoint, error)
        return True

    def _evl_anti_entropy_loop(self) -> None:
        """Every MESH_BACKBONE_EVL_ANTI_ENTROPY_S (60 s): exchange roots
        with every peer for every live run and pull the tail difference
        (SyncExperts, the consumer code path) over the VPC. Forwarding is
        the per-peer outboxes' job alone (evl_forward.py)."""
        try:
            interval = float(
                os.environ.get("MESH_BACKBONE_EVL_ANTI_ENTROPY_S", "60")
                or 60.0
            )
        except ValueError:
            interval = 60.0
        interval = max(0.2, interval)
        next_round = time.monotonic() + interval
        while not self._stop.is_set():
            now = time.monotonic()
            wait = next_round - now
            if wait > 0:
                self._evl_wake.wait(timeout=wait)
            self._evl_wake.clear()
            if self._stop.is_set():
                break
            if time.monotonic() >= next_round:
                next_round = time.monotonic() + interval
                try:
                    self._evl_anti_entropy_round()
                except Exception:  # noqa: BLE001 - loop must survive
                    self._record("evl_anti_entropy_errors")
                    self._evl_warn("evl_round", "evl anti-entropy round failed")

    def _evl_anti_entropy_round(self) -> None:
        with self._runs_lock:
            run_ids = [
                rid for rid, st in self._runs.items()
                if not getattr(st, "retired", False)
            ]
        for run_id in run_ids:
            if self._stop.is_set():
                return
            log = self._evl_for(run_id)
            if log is None:
                continue
            for endpoint in list(self.peers):
                if self._stop.is_set():
                    return
                try:
                    self._evl_pull_from_peer(run_id, log, endpoint)
                except Exception:  # noqa: BLE001 - one peer never stops the rest
                    self._record("evl_anti_entropy_errors")
                    self._evl_warn(
                        f"evl_pull:{endpoint}",
                        "evl anti-entropy pull from %s failed for %s",
                        endpoint, run_id,
                    )
        self._record("evl_anti_entropy_rounds")

    def _evl_pull_from_peer(self, run_id: str, log, endpoint: str) -> None:
        from mesh.runtime.backbone.expert_log import EVL_JOURNAL_CID

        if self._evl_apply_lagging(log):
            # Local apply is behind: a want_all pull would only pile more
            # rows on the applier (b134 relay_d). Resume on a later round.
            self._record("evl_anti_entropy_paused_apply_lag")
            return
        stub = self._peer_stub(endpoint, grpc_only=True)
        # Relay->relay reconciliation streams whole want_all pages of a
        # replica bank (thousands of items, hundreds of MB after a
        # restart); peer_timeout_s (120 s) is the mailbox RPC budget and
        # cut every anti-entropy pull between the four 51f5 relays with
        # DEADLINE_EXCEEDED. Own budget, default 10 min.
        try:
            timeout = float(
                os.environ.get("MESH_BACKBONE_EVL_PULL_TIMEOUT_S", "600")
                or 600.0
            )
        except ValueError:
            timeout = 600.0
        timeout = max(timeout, float(self.config.peer_timeout_s))
        probe = pb.SyncExpertsRequest(
            run_id=run_id, composer_id=int(EVL_JOURNAL_CID), root=str(log.root()),
        )
        head = None
        for msg in stub.SyncExperts(probe, timeout=timeout):
            if msg.header:
                head = msg
            if msg.done:
                break
        if head is None:
            self._record("evl_anti_entropy_no_header")
            return
        if head.root_match:
            self._record("evl_anti_entropy_root_matches")
            return
        # Roots differ: from what WE hold to the peer's latest -- the same
        # request a consumer makes. want_all=True ALWAYS: plan() serves
        # only keys named in `have` otherwise, and the keys a replica
        # lacks entirely are exactly the ones anti-entropy exists for;
        # keys whose (version, checksum) match are omitted either way.
        tail = log.tail() or {}
        have = [
            pb.StateHave(wire_key=str(k), version=int(v), checksum=str(c))
            for k, (v, c) in tail.items()
        ]
        pulled = 0
        # Trusted owner hosting: the peer is not believed about who wrote a version.  It is
        # asked for the slot hosts' statements and a frame enters this log only with one that
        # verifies here (evl_writer_statements.PullVerifier); the statement is kept to be served.
        _pv = None
        _pv_view = self._owner_host_view(str(run_id))
        if _pv_view is not None:
            from mesh.runtime.backbone import evl_writer_statements as _EWS

            _pv = _EWS.PullVerifier(self.store, _pv_view, self._sealed_run_object(), str(run_id), self._record)
        # Paginate IMMEDIATELY (Review EVL r1 P1): a truncated page is
        # re-requested with the refreshed have-vector until the peer says
        # it served everything, bounded so a wedged peer cannot pin the
        # thread. Relays opt into multi-version consolidations: the bank's
        # patch law chains from any exact (version, checksum) base.
        # Per-round wall budget (51f5 2026-09-04): one slow peer must not
        # own this thread for 64 pages x its planning budget; unfinished
        # tails simply continue next round (the pull is resumable by
        # construction: every page is have-vector based).
        try:
            round_budget_s = float(
                os.environ.get("MESH_BACKBONE_EVL_PULL_ROUND_BUDGET_S", "120")
                or 120.0
            )
        except ValueError:
            round_budget_s = 120.0
        round_started = time.monotonic()
        for _page in range(int(os.environ.get("MESH_BACKBONE_EVL_PULL_PAGES", "64") or 64)):
            if time.monotonic() - round_started > round_budget_s:
                self._record("evl_anti_entropy_round_budget_cut")
                break
            request = pb.SyncExpertsRequest(
                run_id=run_id, composer_id=int(EVL_JOURNAL_CID),
                root=str(log.root()), have=have, want_all=True,
                accept_jump_patches=True,
            )
            truncated = False
            for msg in stub.SyncExperts(
                request, timeout=timeout, **({"metadata": _EWS.request_metadata()} if _pv is not None else {}),
            ):
                for item in msg.items:
                    if _pv is not None and _pv.take_special(item):
                        continue
                    if time.monotonic() - round_started > round_budget_s:
                        # Per-ITEM budget too: a page of non-inline items
                        # is one blob fetch per item, and one slow peer
                        # fetch held this thread for minutes (relay_d
                        # 2026-09-04 01:10Z, py-spy in _evl_fetch_peer_blob).
                        self._record("evl_anti_entropy_round_budget_cut")
                        truncated = True
                        break
                    if item.inline and item.payload:
                        frame = bytes(item.payload)
                    else:
                        frame = self._evl_fetch_peer_blob(
                            stub, run_id, str(item.cid), timeout,
                            url=str(getattr(item, "url", "") or ""),
                            endpoint=endpoint,
                        )
                    if not frame:
                        self._record("evl_anti_entropy_missing_payload")
                        continue
                    if _pv is not None and not _pv.verified(frame):
                        continue        # counted there: no statement of the slot's host, no row
                    accepted, _entry, reason = log.append(
                        frame, composer_id=int(EVL_JOURNAL_CID)
                    )
                    if accepted:
                        pulled += 1
                    else:
                        self._record(f"evl_anti_entropy_refused_{reason}")
                    if _pv is not None and (accepted or str(reason) == "duplicate"):
                        _pv.keep(frame)
                if msg.done:
                    truncated = bool(msg.truncated)
                    break
            if not truncated:
                break
            wait_applied = getattr(log, "wait_applied", None)
            if wait_applied is not None:
                wait_applied(log.last_lsn(), 2.0)
            if self._evl_apply_lagging(log):
                self._record("evl_anti_entropy_paused_apply_lag")
                break
            tail = log.tail() or {}
            have = [
                pb.StateHave(wire_key=str(k), version=int(v), checksum=str(c))
                for k, (v, c) in tail.items()
            ]
            self._record("evl_anti_entropy_pages")
        if pulled:
            self._record("evl_anti_entropy_pulled", float(pulled))

    def _evl_plan_slots(self):
        return getattr(self, "_evl_plan_sem", None)

    @staticmethod
    def _evl_apply_lagging(log) -> bool:
        lagging = getattr(log, "apply_lagging", None)
        return bool(lagging()) if lagging is not None else False

    @staticmethod
    def _evl_fetch_peer_blob(
        stub, run_id: str, cid: str, timeout: float, *, url: str = "",
        endpoint: str = "",
    ) -> bytes:
        """Peer blob for an anti-entropy item. Prefer the peer's SIGNED nginx
        URL rewritten onto its VPC address (the signature covers the URI,
        not the host; nginx listens on all addresses) with a short deadline
        -- the python relay's FetchBlob stream was the thing this thread
        sat in for minutes (relay_d 2026-09-04). gRPC FetchBlob stays as the
        fallback, capped at 60 s instead of the 600 s pull deadline."""
        if not cid:
            return b""
        vpc_host = str(endpoint or "").rsplit(":", 1)[0].strip("[]")
        if url and vpc_host and os.environ.get(
            "MESH_BACKBONE_EVL_PEER_BLOB_URL", "1"
        ) != "0":
            try:
                import hashlib as _hashlib
                import urllib.request as _urlreq
                from urllib.parse import urlsplit as _urlsplit, urlunsplit as _urlunsplit

                parts = _urlsplit(url)
                port = parts.port or 9602
                rewritten = _urlunsplit(
                    (parts.scheme or "http", f"{vpc_host}:{port}", parts.path,
                     parts.query, "")
                )
                with _urlreq.urlopen(rewritten, timeout=30.0) as resp:
                    payload = resp.read()
                digest = _hashlib.blake2b(payload, digest_size=32).hexdigest()
                if str(cid).startswith("b2:") and digest == str(cid)[3:]:
                    return payload
            except Exception:  # noqa: BLE001 - fall back to gRPC below
                pass
        chunks: list[bytes] = []
        for chunk in stub.FetchBlob(
            pb.BlobRequest(run_id=run_id, cid=cid),
            timeout=min(float(timeout), 60.0),
        ):
            if chunk.payload:
                chunks.append(bytes(chunk.payload))
            if chunk.last_chunk:
                break
        return b"".join(chunks)

    def _owner_host_publish_precheck(self, header, context) -> tuple[str, bytes | None]:
        """``("", claimed body digest)`` when the stream's first header carries the
        statement of the current holder of slot ``header.composer_id`` at its
        current term; ``(reason, None)`` when it does not; ``("", None)`` when
        trusted owner hosting is not sealed (nothing can be checked before the body)."""
        try:
            view = self._owner_host_view(str(header.run_id))
        except Exception:  # noqa: BLE001
            view = None
        if view is None:
            return "", None
        from mesh.runtime import expert_owner_hosts as _OH

        slot = int(header.composer_id)
        if not 0 <= slot < int(view.slots):
            return "not_key_slot", None
        # the map is read from the control store, as for the check after the body:
        # a host that just lost the slot must not keep the relay reading its bodies
        holder, term = view.current(force=True).holder(slot)
        why, digest = _OH.verify_writer_auth_before_body(
            self._extract_writer_auth_bytes(header, context), run_id=str(header.run_id), slot=slot,
            holder=holder, term=term,
        )
        return (why, None) if why else ("", digest)

    @_gen_gated
    def PublishState(self, request_iterator, context):
        """Owner publish lane (EXPERT_VERSION_LOG.md §3.2): ONE copy of a
        state artifact (or a state_batch container) into this relay's log,
        replicated to peers over the VPC. Framing, generation gate and B5
        fences are exactly Deliver's; the difference is what happens after
        admission -- an append, never a mailbox row."""
        self._require_signed_publication(context)
        header = None
        state = None
        chunks: list[bytes] = []
        received_bytes = 0
        _claimed_digest = None
        _ps_checked_header = None
        # What one publication may make the relay hold: the sealed item limit of
        # the scale profile, and never more than a fixed ceiling.
        _cap = _PUBLISH_STATE_CEILING_BYTES
        if self._expert_scale_limits_sealed():
            _sealed_cap = int(getattr(getattr(self, "config", None), "max_mailbox_item_bytes", 0) or 0)
            if _sealed_cap > 0:
                _cap = min(_cap, _sealed_cap)
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is None:
                    # Header-first admission, exactly like Deliver: the
                    # generation gate and the lane gate both fire before
                    # the body is buffered.
                    state = self._run(frame.header.run_id)
                    self._require_evl_enabled(context)
                    # HOLDER FIRST (trusted owner hosting): the slot holder's
                    # statement is checked on the first header, before one byte
                    # of the body is buffered or a batch is unpacked.
                    _why, _claimed_digest = self._owner_host_publish_precheck(frame.header, context)
                    _ps_guard = self._evidence_guard() if not _why and _claimed_digest is None else None
                    if _ps_guard is not None or (not _why and _claimed_digest is None and self._public_run_sealed()):
                        # Learners are served and no owner hosting is sealed: the
                        # publication needs an author this relay can verify, on its
                        # first header (see _state_author_before_body), and is
                        # bounded like any other item.
                        _cap = min(_cap, int(self._STRICT_ITEM_CEILING_BYTES))
                        _why, _claimed_digest, _ps_mode = self._state_author_before_body(
                            _ps_guard, frame.header, context, relayed=False, publish=True)
                        _why = _why.replace("evl_fenced:", "")
                    if _why:
                        self._record("evl_publish_fenced")
                        self._record("evl_publish_refused_before_body")
                        # the reason word only: the rest of the text carries values the caller chose
                        self._record(f"evl_ingest_fenced_owner_host_{_why.split(':')[0][:48]}")
                        return pb.DeliverAck(
                            accepted=False,
                            error=f"evl_fenced:{_why}: refused on the header, before the body was read",
                        )
                    if _ps_guard is not None or _claimed_digest is not None or self._public_run_sealed():
                        _ps_checked_header = frame.header.SerializeToString(deterministic=True)
                elif (_ps_checked_header is not None
                      and frame.header.SerializeToString(deterministic=True) != _ps_checked_header):
                    # The author was decided on the FIRST header.  A later frame that names another
                    # composer, run, key or statement would be fenced as somebody the check never saw.
                    self._record("evl_publish_fenced")
                    self._record("evl_publish_header_changed_refused")
                    return pb.DeliverAck(
                        accepted=False,
                        error="evl_fenced:header_changed: a publication has one header, the one its author was checked on",
                    )
                header = frame.header
                if int(header.total_bytes or 0) > _cap:
                    self._record("evl_publish_oversized_refused")
                    return pb.DeliverAck(
                        accepted=False, error=f"payload_oversized:declared={int(header.total_bytes)}>{_cap}",
                    )
            if frame.payload:
                if header is None:
                    return pb.DeliverAck(accepted=False, error="stream carried a body before its header")
                received_bytes += len(frame.payload)
                if received_bytes > _cap or (header.total_bytes and received_bytes > int(header.total_bytes)):
                    self._record("evl_publish_oversized_refused")
                    return pb.DeliverAck(
                        accepted=False, error=f"payload_oversized:streamed={received_bytes}>{_cap}",
                    )
                chunks.append(frame.payload)
        if header is None:
            return pb.DeliverAck(accepted=False, error="stream carried no header")
        payload = _join_and_release(chunks)
        if header.total_bytes and len(payload) != header.total_bytes:
            return pb.DeliverAck(
                accepted=False,
                error=f"truncated item: {len(payload)} != {header.total_bytes}",
            )
        if _claimed_digest is not None and hashlib.sha256(payload).digest() != _claimed_digest:
            # the body is not the one the holder signed: refused before it is unpacked
            self._record("evl_publish_fenced")
            self._record("evl_ingest_fenced_owner_host_writer_auth_wrong_payload")
            return pb.DeliverAck(
                accepted=False, error="evl_fenced:writer_auth_wrong_payload: the body is not the one the holder signed",
            )
        if state is None or state.run_id != header.run_id:
            state = self._run(header.run_id)
        if str(header.kind) not in _STATE_KINDS:
            if str(header.kind) == _HEAD_RESTATE_KIND and self._owner_host_view(str(header.run_id)) is not None:
                # Trusted owner hosting: the slot's holder states again, at its term, heads it
                # inherited.  Statements only: no frame, no log row.
                return self._accept_head_restatement(
                    header, payload, self._extract_writer_auth_bytes(header, context), relayed=False)
            self._record("evl_publish_refused_kind")
            return pb.DeliverAck(
                accepted=False, error=f"evl_unsupported_kind:{header.kind}"
            )
        fenced = self._state_publish_fence(header)
        if fenced is not None:
            return fenced
        self._touch_member(state, header.composer_id)
        auth_raw = self._extract_writer_auth_bytes(header, context)
        return self._accept_evl_publish(state, header, payload, relayed=False, auth_raw=auth_raw)

    @_gen_gated
    def SyncExperts(self, request, context):
        """Consumer / peer pull: FIRST message is the header (root_match,
        relay_root, blob_base_url, relay_lsn, keys_known). A root match (or
        a root-only probe) ends there with done=true; otherwise one message
        per ServeItem, payload inline, then a done trailer with truncated
        and total_bytes."""
        self._require_signed_publication(context)
        oa_ok, oa_err = self._verify_open_admission_log_anchor(str(request.run_id))
        if not oa_ok:
            self._record("evl_sync_refused_open_admission")
            context.abort(grpc.StatusCode.PERMISSION_DENIED, oa_err)
        self._run(request.run_id)
        self._require_evl_enabled(context)
        log = self._evl_for(request.run_id)
        if log is None:
            context.abort(grpc.StatusCode.UNAVAILABLE, "evl_unavailable")
        self._record("evl_sync_requests")
        # Settle: the log's bank (root/tail/plan) is advanced by its own
        # applier thread; a sync racing a publish by milliseconds must not
        # answer with the pre-apply root and force a pointless re-sync.
        # Bounded (default 1 s) -- a wedged applier never parks a consumer.
        wait_applied = getattr(log, "wait_applied", None)
        if wait_applied is not None:
            try:
                settle_s = float(
                    os.environ.get("MESH_BACKBONE_EVL_SYNC_SETTLE_S", "1.0")
                    or 1.0
                )
            except ValueError:
                settle_s = 1.0
            last_lsn = int(log.last_lsn() or 0)
            applied_lsn = getattr(log, "applied_lsn", None)
            if (
                settle_s > 0 and applied_lsn is not None
                and last_lsn - int(applied_lsn()) > _evl_sync_settle_max_lag()
            ):
                # Far behind (b134 relay_d: a genesis burst the applier never
                # caught up with): the wait cannot settle, it only adds a
                # second to every sync and parks a handler thread.
                self._record("evl_sync_settle_skipped")
            elif settle_s > 0 and not wait_applied(last_lsn, settle_s):
                self._record("evl_sync_unsettled")
        relay_root = str(log.root() or "")
        want_all = bool(request.want_all)
        root_match = (
            bool(request.root) and str(request.root) == relay_root
            and not want_all
        )
        head = pb.SyncExpertsResponse(
            header=True,
            root_match=root_match,
            relay_root=relay_root,
            blob_base_url=os.environ.get("MESH_EVL_BLOB_BASE_URL", ""),
            relay_lsn=int(log.last_lsn() or 0),
            keys_known=int(log.keys_known() or 0),
        )
        if root_match:
            self._record("evl_sync_root_matches")
            # A reader that holds everything still learns of a new census (the census moves on
            # exactly when versions do not): the record follows the header, then the trailer.
            _census_item = None
            if self._expert_census_view(str(request.run_id)) is not None:
                _rm_md = {}
                for _m in (context.invocation_metadata() if hasattr(context, "invocation_metadata") else None) or ():
                    try:
                        _rm_md[str(_m[0]).lower()] = _m[1].decode("utf-8", "ignore") if isinstance(_m[1], bytes) else str(_m[1])
                    except Exception:  # noqa: BLE001
                        continue
                _census_item = self._expert_census_item(str(request.run_id), _rm_md)
            if _census_item is None:
                head.done = True
                yield head
                return
            yield head
            yield pb.SyncExpertsResponse(items=[_census_item])
            yield pb.SyncExpertsResponse(done=True, truncated=False)
            return
        yield head
        inv_md = context.invocation_metadata() if hasattr(context, "invocation_metadata") else None
        md_dict: dict[str, str] = {}
        if inv_md:
            for item_md in inv_md:
                try:
                    k_md = str(item_md[0]).lower()
                    v_md = item_md[1]
                    if isinstance(v_md, bytes):
                        v_md = v_md.decode("utf-8", errors="ignore")
                    md_dict[k_md] = str(v_md)
                except Exception:
                    continue
        from mesh.runtime.backbone import evl_writer_statements as _EWS

        _ws_wanted = _EWS.wanted(md_dict) and self._owner_host_view(str(request.run_id)) is not None
        _ws_sent_maps = _EWS.known_maps(md_dict) if _ws_wanted else set()
        if "x-mesh-evl-census-known" in md_dict:
            # the validators' learner census, to a reader that said which epoch it holds
            _census_item = self._expert_census_item(str(request.run_id), md_dict)
            if _census_item is not None:
                yield pb.SyncExpertsResponse(items=[_census_item])
            if md_dict.get("x-mesh-evl-census-only") == "1":
                yield pb.SyncExpertsResponse(done=True)
                return
        if md_dict.get("x-mesh-evl-metadata-only") == "1":
            # Metadata-only paged listing for failover/adoption digest verification (zero payload I/O,
            # no 64 MiB payload cap, scales to 1,920+ experts at launch shape).
            cursor = md_dict.get("x-mesh-evl-cursor", "")
            try:
                page_limit = max(1, min(4096, int(md_dict.get("x-mesh-evl-page-limit", "512") or 512)))
            except ValueError:
                page_limit = 512
            tail_map = log.tail() or {}
            keys_after = sorted(k for k in tail_map.keys() if (not cursor or k > cursor))
            page_keys = keys_after[:page_limit]
            has_more = len(keys_after) > len(page_keys)
            if _ws_wanted:
                # A reader that asked for the writers' statements gets the one kept for each listed
                # head too (a slot's new holder reads them to state its inherited heads again).
                from types import SimpleNamespace as _NS

                for k in page_keys:
                    for _ws_extra in _EWS.extra_items(
                        self.store, str(request.run_id),
                        _NS(wire_key=str(k), new_version=int(tail_map[k][0]), new_checksum=str(tail_map[k][1] or "")),
                        _ws_sent_maps,
                        lambda **kw: pb.ServeItem(cid="", base_version=0, nbytes=len(kw["payload"]), inline=True, url="", **kw),
                    ):
                        yield pb.SyncExpertsResponse(items=[_ws_extra])
            if page_keys:
                yield pb.SyncExpertsResponse(
                    items=[
                        pb.ServeItem(
                            wire_key=str(k),
                            kind="keyframe",
                            cid="",
                            base_version=0,
                            new_version=int(tail_map[k][0]),
                            new_checksum=str(tail_map[k][1] or ""),
                            nbytes=0,
                            inline=False,
                            payload=b"",
                            url="",
                        )
                        for k in page_keys
                    ]
                )
            self._record("evl_sync_metadata_pages")
            yield pb.SyncExpertsResponse(done=True, truncated=bool(has_more), total_bytes=0)
            return
        if not request.have and not want_all:
            # Root-only probe with a mismatch: the caller comes back with
            # its have-vector.
            yield pb.SyncExpertsResponse(done=True, truncated=False)
            return
        max_bytes = int(request.max_bytes) or _EVL_DEFAULT_MAX_BYTES
        # Relay-side page ceiling (51f5 box-n stall): the consumer asks for
        # up to 192 MiB, but a page must plan AND stream inside the
        # consumer's deadline or it installs nothing. Item/time bounds live
        # in ExpertVersionLog.plan (MESH_BACKBONE_EVL_PAGE_MAX_ITEMS /
        # MESH_BACKBONE_EVL_PLAN_BUDGET_S); this caps the bytes.
        try:
            _page_cap = int(
                os.environ.get(
                    "MESH_BACKBONE_EVL_PAGE_MAX_BYTES", str(32 * 1024 * 1024)
                ) or 32 * 1024 * 1024
            )
        except ValueError:
            _page_cap = 32 * 1024 * 1024
        if _page_cap > 0:
            max_bytes = min(max_bytes, _page_cap)
        have = [
            (str(h.wire_key), int(h.version), str(h.checksum))
            for h in request.have
        ]
        # Plan shedding (b134 relay_d, 1024 grpc workers): with every plan
        # slot busy, answer at once with an empty truncated page (the
        # consumer re-syncs in ~1 s) instead of parking another worker.
        slots = self._evl_plan_slots()
        if slots is not None and not slots.acquire(blocking=False):
            self._record("evl_sync_plan_shed")
            yield pb.SyncExpertsResponse(done=True, truncated=True)
            return
        from mesh.runtime.expert_sync_scale import decode_sync_metadata_full

        inv_md = context.invocation_metadata() if hasattr(context, "invocation_metadata") else None
        max_staleness, max_staleness_s, priority_keys = decode_sync_metadata_full(inv_md)
        try:
            from mesh.control.cache_budget import relay_memory_gate
            plan_kwargs = dict(
                want_all=want_all,
                max_bytes=max_bytes,
                jump_patches=bool(request.accept_jump_patches),
            )
            if max_staleness > 0 or max_staleness_s > 0.0 or priority_keys is not None:
                plan_kwargs["priority_keys"] = priority_keys
                plan_kwargs["max_staleness_versions"] = max_staleness
                plan_kwargs["max_staleness_seconds"] = max_staleness_s
                _req_run_id = str(request.run_id)
                plan_kwargs["composer_id"] = int(request.composer_id)
                with self._runs_lock:
                    _run_state = self._runs.get(_req_run_id)
                _ws = int(getattr(_run_state, "world_size", 0) or 0) if _run_state is not None else 0
                from mesh.runtime.expert_sync_scale import resolve_sampling_fleet_size

                _eff_fleet = resolve_sampling_fleet_size(
                    self._sealed_expert_lane_policy(),
                    fallback_world_size=max(1, _ws),
                )
                _census_fleet = self._expert_census_plan_fleet(_req_run_id)
                if _census_fleet:
                    _eff_fleet = _census_fleet
                plan_kwargs["fleet_size"] = _eff_fleet
                _owner_cache: dict[tuple[int, int], int] = {}

                def _resolve_owner(l_idx: int, e_idx: int) -> int:
                    ck = (l_idx, e_idx)
                    cached = _owner_cache.get(ck)
                    if cached is not None:
                        return cached
                    ow = self._evl_key_owner(_req_run_id, f"moe{l_idx}.expert{e_idx}")
                    if ow is None:
                        ow = self._evl_plan_owner_fallback(_req_run_id, l_idx, e_idx, _eff_fleet)
                    res = int(ow) if ow is not None else -1
                    _owner_cache[ck] = res
                    return res

                plan_kwargs["owner_of"] = _resolve_owner
            with relay_memory_gate().admit_large_payload("SyncExperts.plan"):
                items, truncated = log.plan(have, **plan_kwargs)
        finally:
            if slots is not None:
                slots.release()
        total = 0
        served = 0
        inline_max = int(
            os.environ.get("MESH_EVL_INLINE_MAX_BYTES", str(1024 * 1024))
            or 1024 * 1024
        )
        blob_base = _evl_blob_base_url()
        for item in items:
            payload = bytes(item.payload)
            total += len(payload)
            served += 1
            url = ""
            if blob_base and item.cid:
                # nginx data plane: SIGNED url, never inline (Stage C).
                # A missing secret falls back to inline so trainers are
                # never handed a url nginx would refuse.
                url = _evl_signed_blob_url(blob_base, str(item.cid))
                if not url:
                    self._record("evl_blob_url_unsigned_fallback")
            if url:
                inline = False
            else:
                # Inline only up to inline_max (Review EVL r2 P1); a bigger
                # frame is served by cid (FetchBlob).
                inline = len(payload) <= inline_max or not item.cid
            if _ws_wanted:
                # the writer's statement of this version (and once per stream the owner host
                # map it verifies under) goes out BEFORE the item it speaks for
                for _ws_extra in _EWS.extra_items(
                    self.store, str(request.run_id), item, _ws_sent_maps,
                    lambda **kw: pb.ServeItem(cid="", base_version=0, nbytes=len(kw["payload"]), inline=True, url="", **kw),
                ):
                    yield pb.SyncExpertsResponse(items=[_ws_extra])
            yield pb.SyncExpertsResponse(
                items=[
                    pb.ServeItem(
                        wire_key=str(item.wire_key),
                        kind=str(item.kind),
                        cid=str(item.cid or ""),
                        base_version=int(item.base_version),
                        new_version=int(item.new_version),
                        new_checksum=str(item.new_checksum or ""),
                        nbytes=len(payload),
                        inline=bool(inline),
                        payload=payload if inline else b"",
                        url=url,
                    )
                ]
            )
        self._record("evl_sync_items", float(served))
        self._record("evl_sync_bytes", float(total))
        if truncated:
            self._record("evl_sync_truncated")
        yield pb.SyncExpertsResponse(
            done=True, truncated=bool(truncated), total_bytes=total
        )

    @_gen_gated
    def FetchBlob(self, request, context):
        """cid -> bytes, chunked; the gRPC fallback for the nginx blob
        plane. Blob roots are the log's rows, so a cid the log served is
        fetchable until its GC horizon passes."""
        self._require_signed_publication(context)
        oa_ok, oa_err = self._verify_open_admission_log_anchor(str(request.run_id))
        if not oa_ok:
            self._record("evl_sync_refused_open_admission")
            context.abort(grpc.StatusCode.PERMISSION_DENIED, oa_err)
        self._run(request.run_id)
        self._require_evl_enabled(context)
        cid = str(request.cid or "")
        blob = None
        # Shape-check BEFORE the path derivation: the blob store fans a
        # cid's hex digest into directories, so an arbitrary string here
        # would be a path, not an address.
        if _CID_RE.match(cid):
            log = self._evl_for(request.run_id)
            if log is not None and hasattr(log, "get_cached_frame"):
                blob = log.get_cached_frame(cid)
            if blob is None:
                try:
                    blob = self.store.blobs.get(cid)
                except FileNotFoundError:
                    blob = None
        if blob is None:
            self._record("evl_blob_misses")
            context.abort(grpc.StatusCode.NOT_FOUND, f"blob_not_found:{cid}")
        self._record("evl_blob_fetches")
        self._record("evl_blob_bytes", float(len(blob)))
        total = len(blob)
        for offset in range(0, max(total, 1), _CHUNK):
            piece = blob[offset : offset + _CHUNK]
            yield pb.BlobChunk(
                payload=piece,
                last_chunk=offset + _CHUNK >= total,
                total_bytes=total,
            )

    # ----------------------------------------------- canonical trunk chain --
    def register_trunk_chain(self, chain) -> None:
        """Attach a TrunkChain for its run (tests / embedding launcher)."""
        with self._trunk_lock:
            self._trunk_chains[chain.run_id] = chain

    def trunk_chain(self, run_id: str):
        """The run's chain, built from MESH_TRUNK_GENESIS_FILE on first use
        when that spec names this run; None when the lane is off."""
        with self._trunk_lock:
            chain = self._trunk_chains.get(run_id)
            if chain is not None:
                return chain
            path = os.environ.get("MESH_TRUNK_GENESIS_FILE", "")
            if not path or self.store is None:
                return None
            from mesh.runtime.backbone.trunk_chain import TrunkChain

            try:
                spec = TrunkChain.load_genesis_file(path)
                if str(spec.get("run_id", "")) != str(run_id):
                    return None
                # The relay has no canonical-state holder yet: records
                # carry the M0 STUB post digest (aggregation.post_digest_stub).
                logger.warning(
                    "trunk chain for run=%s uses the M0 stub post-state digest",
                    run_id,
                )
                chain = TrunkChain.from_spec(self.store, spec, run_id=run_id)
            except Exception:  # noqa: BLE001 - a bad genesis is loud, not fatal
                logger.exception("trunk genesis %s failed for run=%s", path, run_id)
                return None
            self._trunk_chains[run_id] = chain
            return chain

    def _require_trunk(self, run_id: str, context):
        chain = self.trunk_chain(run_id)
        if chain is None:
            self._record("trunk_rpc_disabled")
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "trunk_disabled: relay runs without a trunk chain for this run",
            )
        return chain

    @_gen_gated
    def TrunkOffer(self, request_iterator, context):
        """OfferBinding + CSRC bytes -> Admission (trunk_chain.offer)."""
        from mesh.runtime.canonical_root import OfferBinding

        self._refuse_unauthenticated_lane(context, "TrunkOffer")
        self._refuse_unsigned_trunk_lane(context, "TrunkOffer")

        header = None
        chunks: list[bytes] = []
        received = 0
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is not None:
                    return pb.TrunkOfferAck(admitted=False, reason="malformed")
                header = frame.header
                self._run(header.run_id)
                if header.total_bytes > self.config.csrda_max_contrib_bytes:
                    self._record("trunk_oversize_refused")
                    return pb.TrunkOfferAck(admitted=False, reason="malformed")
            if frame.payload:
                chunks.append(frame.payload)
                received += len(frame.payload)
                if received > self.config.csrda_max_contrib_bytes:
                    self._record("trunk_oversize_refused")
                    return pb.TrunkOfferAck(admitted=False, reason="malformed")
        if header is None:
            return pb.TrunkOfferAck(admitted=False, reason="malformed")
        chain = self._require_trunk(header.run_id, context)
        payload = b"".join(chunks)
        if header.total_bytes and len(payload) != header.total_bytes:
            return pb.TrunkOfferAck(admitted=False, reason="payload_mismatch")
        try:
            binding = OfferBinding.from_dict(json.loads(header.binding_json))
        except Exception:  # noqa: BLE001 - any bad binding is one reason
            return pb.TrunkOfferAck(admitted=False, reason="malformed")
        # R2 lane fence: a fenced node's canonical-root offers are refused.
        _fence = self._lane_fence_node(header.run_id, int(binding.node_id))
        if _fence:
            self._record("trunk_offer_lane_fenced")
            root = chain.current_root()
            return pb.TrunkOfferAck(
                admitted=False, reason=str(_fence), root_hash=root.hash,
                fragment_seq=-1, halted=bool(chain.halted),
            )
        adm = chain.offer(binding, payload)
        if adm.ok:
            self._note_progress(header.run_id, int(binding.node_id), "trunk_offer")
        root = chain.current_root()
        frag = int(binding.fragment_id)
        seq = root.fragment_seq(frag) if 0 <= frag < len(root.fragments) else -1
        self._record("trunk_offers_admitted" if adm.ok else "trunk_offers_refused")
        return pb.TrunkOfferAck(
            admitted=bool(adm.ok), reason=str(adm.reason), root_hash=root.hash,
            fragment_seq=int(seq), halted=bool(chain.halted),
        )

    @_gen_gated
    def TrunkRoot(self, request, context):
        self._run(request.run_id)
        chain = self._require_trunk(request.run_id, context)
        root = chain.current_root()
        return pb.TrunkRootResponse(
            root_json=root.canonical_bytes().decode("utf-8"), root_hash=root.hash,
            term=int(chain.term), halted=bool(chain.halted),
            bounds_id=str(chain.bounds.bounds_id),
            # {node_id: {incarnation, weight, owner}}: owners AND learners
            # (learner evidence is used at its weight; owners make quorum).
            roster_json=json.dumps(
                chain.roster_dict(), sort_keys=True, separators=(",", ":"),
            ),
        )

    @_gen_gated
    def TrunkRecords(self, request, context):
        self._run(request.run_id)
        chain = self._require_trunk(request.run_id, context)
        limit = int(request.max_records) or 512
        for rec in chain.records_since(int(request.fragment_id), int(request.since_seq), limit=limit):
            yield pb.TrunkRecordItem(
                record_json=rec.canonical_bytes().decode("utf-8"),
                record_hash=rec.hash, seq=int(rec.seq),
            )

    @_gen_gated
    def TrunkPutBlob(self, request_iterator, context):
        """A CID-addressed payload from the canonical-state holder (absolute
        snapshot). Never a delta: those are written by round close only."""
        self._refuse_unauthenticated_lane(context, "TrunkPutBlob")
        self._refuse_unsigned_trunk_lane(context, "TrunkPutBlob")
        header = None
        chunks: list[bytes] = []
        received = 0
        cap = int(self.config.trunk_max_blob_bytes)
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is not None:
                    return pb.TrunkBlobAck(accepted=False, reason="malformed")
                header = frame.header
                self._run(header.run_id)
                if header.total_bytes > cap:
                    self._record("trunk_blob_oversize_refused")
                    return pb.TrunkBlobAck(accepted=False, reason="too_large")
            if frame.payload:
                chunks.append(frame.payload)
                received += len(frame.payload)
                if received > cap:
                    self._record("trunk_blob_oversize_refused")
                    return pb.TrunkBlobAck(accepted=False, reason="too_large")
        if header is None:
            return pb.TrunkBlobAck(accepted=False, reason="malformed")
        chain = self._require_trunk(header.run_id, context)
        payload = b"".join(chunks)
        if header.total_bytes and len(payload) != header.total_bytes:
            return pb.TrunkBlobAck(accepted=False, reason="malformed")
        kind = str(header.kind or "")
        if not payload or not kind or kind == "delta":
            return pb.TrunkBlobAck(accepted=False, reason="malformed")
        cid = chain.put_blob(payload, kind=kind, label=str(header.label or ""))
        self._record("trunk_blobs_put")
        return pb.TrunkBlobAck(accepted=True, cid=cid, reason="accepted")

    @_gen_gated
    def TrunkFetchBlob(self, request, context):
        """cid -> bytes, chunked, for CIDs the run's chain names (an
        UPDATE delta or a put blob); anything else is NOT_FOUND."""
        self._run(request.run_id)
        chain = self._require_trunk(request.run_id, context)
        cid = str(request.cid or "")
        blob = chain.get_blob(cid) if _CID_RE.match(cid) else None
        if blob is None:
            self._record("trunk_blob_misses")
            context.abort(grpc.StatusCode.NOT_FOUND, f"trunk_blob_not_found:{cid}")
        self._record("trunk_blob_fetches")
        self._record("trunk_blob_bytes", float(len(blob)))
        total = len(blob)
        for offset in range(0, max(total, 1), _CHUNK):
            piece = blob[offset : offset + _CHUNK]
            yield pb.BlobChunk(
                payload=piece, last_chunk=offset + _CHUNK >= total, total_bytes=total,
            )

    # ------------------------------------------------- trunk homes (S3) --
    def _trunk_auth(self):
        with self._trunk_lock:
            dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
            dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
            if self._trunk_auth_verifier is not None:
                if getattr(self._trunk_auth_verifier, "_dyn_runtime", None) is None and dyn_rt is not None:
                    self._trunk_auth_verifier._dyn_runtime = dyn_rt
                return self._trunk_auth_verifier
            from mesh.runtime.backbone.trunk_auth import RelayTrunkAuthVerifier
            self._trunk_auth_verifier = RelayTrunkAuthVerifier.from_env_or_policy(
                store_path=self.config.store_path,
                dyn_runtime=dyn_rt,
            )
            return self._trunk_auth_verifier

    @staticmethod
    def _sealed_trunk_home_env(ro) -> dict:
        """The settings a relay's trunk home reads as variables, as the verified run object seals them
        (the launcher hands the same values to the relay as variables; here the relay takes them from
        the run object itself, so a variable that differs does not decide)."""
        if not isinstance(ro, dict) or not isinstance(ro.get("legacy_trunk_home"), dict):
            return {}
        from mesh.control import trunk_authority as _TA

        names = ("MESH_TRUNK_KEEP_ABSOLUTES", "MESH_TRUNK_KEEP_CHECKPOINTS", "MESH_TRUNK_ENVELOPE_REPLICATE",
                 "MESH_TRUNK_DYNAMIC_HOMES", "MESH_TRUNK_N_HOMES", "MESH_TRUNK_HOME_MAX_INC_PER_LEARNER_ROUND",
                 "MESH_TRUNK_HOME_MAX_BYTES_PER_LEARNER_ROUND", "MESH_TRUNK_HOME_MAX_PENDING_ENVELOPES",
                 "MESH_TRUNK_HOME_MAX_PENDING_BYTES")
        try:
            env = {**_TA.sealed_scale_env(ro), **_TA.sealed_relay_storage_env(ro)}
        except Exception:  # noqa: BLE001 - a block that cannot be read seals nothing here
            return {}
        return {k: v for k, v in env.items() if k in names}

    def trunk_home(self):
        """This relay's TrunkHome (mesh/runtime/backbone/trunk_home.py):
        home for ``home_of(p, self.backbones) == self.backbone_self``,
        mirror for every other fragment. None without a durable store."""
        with self._trunk_lock:
            if self._trunk_home is not None:
                return self._trunk_home
            if self.store is None:
                return None
            from mesh.runtime.backbone.trunk_home import TrunkHome

            ro = getattr(self, "dyn_run_object", None)
            if not isinstance(ro, dict):
                _disp = getattr(self, "dyn_dispatcher", None)
                _rt = getattr(getattr(_disp, "context", None), "relay_runtime", None)
                ro = getattr(_rt, "ro", None)
            sealed_keep_blobs = None
            if isinstance(ro, dict):
                if isinstance(ro.get("relay_tier_policy"), dict) and hasattr(self.store, "set_sealed_blob_gc"):
                    self.store.set_sealed_blob_gc(True)
                lth = ro.get("legacy_trunk_home")
                # The sealed number of published blobs a relay keeps per fragment is the rowed key
                # legacy_trunk_home.relay_keep_blobs (trunk_authority validates it, 1..4096). This read
                # used to ask for a nested map "policy" that no sealed run object can hold (the key has
                # no row and trunk_authority knows no such key), so the sealed value never reached the
                # relay from the run object, and a value left in the process environment took its place.
                if isinstance(lth, dict) and lth.get("relay_keep_blobs") is not None:
                    try:
                        sealed_keep_blobs = max(1, int(lth["relay_keep_blobs"]))
                    except (TypeError, ValueError):
                        sealed_keep_blobs = None
            self._trunk_home = TrunkHome(
                store=self.store, relays=self.backbones, self_relay=self.backbone_self,
                peer_stub=lambda endpoint: self._peer_stub(endpoint, grpc_only=True),
                max_envelope_bytes=int(self.config.csrda_max_contrib_bytes),
                max_blob_bytes=int(self.config.trunk_max_blob_bytes),
                keep_blobs=sealed_keep_blobs,
                sealed_env=self._sealed_trunk_home_env(ro),
            )
            self._trunk_home._auth_verifier = self._trunk_auth()
            if isinstance(ro, dict) and isinstance(ro.get("legacy_trunk_home"), dict) \
                    and ro["legacy_trunk_home"].get("relay_mirror_evict") is True:
                self._trunk_home.mirror_evict = True   # sealed: a mirror keeps keep_blobs blobs per fragment
            if isinstance(ro, dict):
                from mesh.control import trunk_authority as _ta_hold
                _hold_s, _hold_bytes = _ta_hold.sealed_relay_offer_hold(ro)
                if _hold_s > 0:     # sealed: a covered offer is kept this long for the independent checker's copy
                    self._trunk_home.offer_hold_s = _hold_s
                    self._trunk_home.offer_hold_max_bytes = _hold_bytes
            _ro = self._sealed_run_object()
            from mesh.control import trunk_outage as _trunk_outage
            if _trunk_outage.sealed_true(_ro, "start_relay_majority"):
                # sealed: a head whose home relay does not answer is answered stale, not with an exception
                self._trunk_home.stale_head_when_home_silent = True
            if isinstance(_ro, dict) and isinstance(_ro.get("relay_tier_policy"), dict):
                self._trunk_home.single_head_check = True
                from mesh.control import request_line as _request_line    # sealed request_line only
                if _request_line.settings(_ro) is not None and hasattr(self.store, "trunk_ro_reads"):
                    self.store.trunk_ro_reads = True
                from mesh.control import relay_capacity as _relay_capacity    # sealed relay_capacity only
                _pull_s = _relay_capacity.mirror_pull_min_s(_ro)
                if _pull_s is not None:
                    self._trunk_home.mirror_pull_min_s = max(float(self._trunk_home.mirror_pull_min_s), _pull_s)
            if isinstance(_ro, dict) and isinstance(_ro.get("legacy_trunk_home"), dict):
                self._trunk_home._dynamic_homes_enabled = bool(
                    _ro["legacy_trunk_home"].get("dynamic_homes", False)
                )
                _seat_dir = self._seat_directory()
                if _seat_dir is not None:
                    # the relay serves a seat only while the signed record names ITS key as the holder,
                    # and the control store, not this relay's disk, decides lease terms
                    self._trunk_home.attach_seats(_seat_dir, self._seat_self_relay_id())
            # sealed offers_stay_compact: asked per run when this relay copies retained offers from another
            self._trunk_home._offers_stay_compact = self._trunk_offers_stay_compact_sealed
            return self._trunk_home

    @staticmethod
    def _context_meta_map(context) -> dict[str, str]:
        if context is None or not hasattr(context, "invocation_metadata"):
            return {}
        try:
            md = context.invocation_metadata() or ()
        except Exception:
            return {}
        out: dict[str, str] = {}
        for item in md:
            k = item[0] if isinstance(item, tuple) else getattr(item, "key", "")
            v = item[1] if isinstance(item, tuple) else getattr(item, "value", "")
            out[str(k).lower()] = str(v)
        return out

    def _trunk_install_on_turn_sealed(self, run_id: str) -> bool:
        """True only when the run object this relay follows seals
        ``legacy_trunk_home.install_on_turn`` (TRUNK_DOWNLINK.md): the relay
        then composes the absolute of a requested version."""
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return False
        lth = ro.get("legacy_trunk_home")
        return isinstance(lth, dict) and lth.get("install_on_turn") is True

    def _trunk_skip_stale_sealed(self, run_id: str) -> bool:
        """True only when the run object this relay follows seals
        ``legacy_trunk_home.skip_stale_pull`` (TRUNK_DOWNLINK.md section 9):
        the relay then refuses an offer for a round whose record it already
        holds instead of acknowledging and storing it."""
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return False
        lth = ro.get("legacy_trunk_home")
        return isinstance(lth, dict) and lth.get("skip_stale_pull") is True

    def _trunk_egress_meter(self, run_id: str):
        """The per-caller meter of trunk read bytes when the run object this relay follows seals
        ``legacy_trunk_home.relay_egress_budget`` (trunk_egress.py); None otherwise (reads are then
        not counted per caller, as before)."""
        meters = self.__dict__.setdefault("_trunk_egress_meters", {})
        hit = meters.get(str(run_id))
        if hit is not None:
            return hit
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return None
        lth = ro.get("legacy_trunk_home")
        sealed = lth.get("relay_egress_budget") if isinstance(lth, dict) else None
        if not isinstance(sealed, dict):
            return None
        from mesh.runtime.backbone import trunk_egress as _egress

        def _alarm(alarm: dict) -> None:
            self._record("trunk_egress_budget_alarms")
            logger.error("trunk_EGRESS_BUDGET=%s", json.dumps(dict(alarm, run_id=str(run_id)), sort_keys=True))

        try:
            meter = _egress.meter_from_sealed(sealed, on_alarm=_alarm)
        except ValueError:
            return None
        with self._trunk_lock:
            return meters.setdefault(str(run_id), meter)

    def _trunk_egress_caller(self, context) -> tuple:
        from mesh.runtime.backbone import trunk_egress as _egress
        try:
            peer = str(context.peer() or "")
        except Exception:  # noqa: BLE001
            peer = ""
        return _egress.caller_keys(peer, self._context_meta_map(context).get(_egress.READER_HEADER, ""))

    def _trunk_sealed_serve(self):
        """The sealed-envelope serving state (sealed_serve.py) when the run object this relay follows
        seals ``transport_security.content_keys``, else None: nothing is sealed, counted or refused."""
        ro = self._sealed_run_object()
        hit = self.__dict__.get("_trunk_sealed_serve_hit")
        if hit is not None and hit[0] is ro:
            return hit[1]
        if not isinstance(ro, dict) or not isinstance(ro.get("transport_security"), dict):
            state = None
        else:
            from . import sealed_serve as _sealed_serve
            with self._trunk_lock:
                hit = self.__dict__.get("_trunk_sealed_serve_hit")
                if hit is not None and hit[0] is ro:
                    return hit[1]
                state = _sealed_serve.for_relay(self, ro)
                self._trunk_sealed_serve_hit = (ro, state)
                return state
        self._trunk_sealed_serve_hit = (ro, state)
        return state

    def _trunk_absolute_zstd_level(self, run_id: str, context) -> int:
        """The zstd level an absolute is served at to THIS caller: the run's sealed
        ``legacy_trunk_home.publication_zstd_level`` when the caller asked for it with the
        ``x-mesh-trunk-accept-zstd`` header (a learner under the key does), else 0 (the absolute as
        stored: every other reader, and every run without the key)."""
        if self._context_meta_map(context).get("x-mesh-trunk-accept-zstd", "").strip() != "1":
            return 0
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return 0
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return 0
        lth = ro.get("legacy_trunk_home")
        level = lth.get("publication_zstd_level") if isinstance(lth, dict) else None
        return int(level) if type(level) is int and 1 <= level <= 19 else 0

    def _trunk_offer_coding_sealed(self, run_id: str) -> bool:
        """True only when the run object this relay follows seals
        ``legacy_trunk_home.offer_coding`` ("compact1", csrc_compact.py): the relay
        then expands compact offer frames on upload. Otherwise an upload is
        never touched."""
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return False
        lth = ro.get("legacy_trunk_home")
        return isinstance(lth, dict) and lth.get("offer_coding") == "compact1"

    def _trunk_offers_stay_compact_sealed(self, run_id: str) -> bool:
        """True only when the run object this relay follows seals
        ``legacy_trunk_home.offers_stay_compact`` (with ``offer_coding``): the
        relay still expands a compact offer frame in memory and makes every
        check on the expanded frame, then stores, copies and hands on the
        frame AS UPLOADED. Otherwise the expanded frame is kept, as before."""
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return False
        lth = ro.get("legacy_trunk_home")
        return (isinstance(lth, dict) and lth.get("offers_stay_compact") is True
                and lth.get("offer_coding") == "compact1")

    def _dynamic_homes_sealed_enabled(self, home, run_id: str) -> bool:
        """Fail-closed check that dynamic homes is enabled on this relay AND
        in the sealed RunObject (when attached)."""
        if not bool(getattr(home, "_dynamic_homes_enabled", False)):
            return False
        _rt, _ro = self._dyn_relay_runtime_for_run(run_id)
        if not isinstance(_ro, dict):
            _ro = self._sealed_run_object()
        if isinstance(_ro, dict):
            lth = _ro.get("legacy_trunk_home")
            if not isinstance(lth, dict) or not bool(lth.get("dynamic_homes", False)):
                return False
        return True

    def _unknown_fragments(self, fragment_ids) -> bool:
        """True when a read of the trunk home (the four that need no key, the three state reads, and the
        worker front of the version fetch) names a fragment the sealed public run does not
        have (or more fragments than it has).  The trunk home keeps tables per fragment, and a mirror
        asks the home once for each fragment it has not seen: a fragment id is the caller's own
        number until it is checked against the sealed count.  False (no check, as before) on a run
        that is not open to the public or that seals no fragment count."""
        if not self._anyone_can_call():
            return False
        ro = self._sealed_run_object()
        lth = ro.get("legacy_trunk_home") if isinstance(ro, dict) else None
        try:
            n = int(lth.get("n_fragments", 0) or 0) if isinstance(lth, dict) else 0
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return False
        ids = [int(f) for f in fragment_ids]
        if len(ids) > n or any(f < 0 or f >= n for f in ids):
            self._record("trunk_read_unknown_fragment_refused")
            return True
        return False

    def _refuse_unknown_fragments(self, context, fragment_ids) -> None:
        if self._unknown_fragments(fragment_ids):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "unknown_fragment: not a fragment of this run")

    def _require_trunk_home(self, context):
        home = self.trunk_home()
        if home is None:
            self._record("trunk_home_rpc_disabled")
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "trunk_home_disabled: relay runs without a durable store",
            )
        return home

    @staticmethod
    def _trunk_capped(frames, cap: int):
        from mesh.runtime.backbone.trunk_home import TrunkHomeError

        received = 0
        for frame in frames:
            if frame.payload:
                received += len(frame.payload)
                if received > cap:
                    raise TrunkHomeError("too_large")
            yield frame

    @staticmethod
    def _trunk_reason(exc) -> str:
        return "too_large" if "too_large" in str(exc) else "malformed"

    # A caller that holds a key (keys are free to make) is refused on its first frame when the key
    # is not admitted.  Under admission by join token or by the open admission log that decision can
    # read the control store, so it is bounded per address: after this many refused keys from one
    # address in the window, that address is answered without a read, except for keys this relay
    # admitted recently (learners behind one address are not shut out by a neighbour's refusals).
    _TRUNK_SUBMIT_REFUSALS_PER_ADDR = 16
    _TRUNK_SUBMIT_PENDING_KEYS_PER_ADDR = 64     # distinct keys whose decision is in flight at once
    _TRUNK_SUBMIT_REFUSAL_WINDOW_S = 60.0
    _TRUNK_SUBMIT_ADDRS_TRACKED = 4096
    _TRUNK_SUBMIT_ADMITTED_TRACKED = 16384
    _TRUNK_SUBMIT_ADMITTED_TTL_S = 600.0

    def _trunk_submit_limiter(self) -> dict:
        st = self.__dict__.get("_trunk_submit_limit_state")
        if st is None:
            with self._trunk_lock:
                st = self.__dict__.setdefault("_trunk_submit_limit_state", {
                    "lock": threading.Lock(), "refused": OrderedDict(), "admitted": OrderedDict(), "pending": {},
                    "statements": OrderedDict(),
                })
        return st

    # A learner signs a fresh statement for every attempt of an upload (its timestamp is in the
    # signature), so no honest caller presents one statement twice.  A statement seen on the wire
    # could otherwise be presented again inside the freshness window to make the relay read one
    # more body each time.  The relay remembers the statements whose body it has begun to read,
    # for the freshness window, and refuses a statement it has already taken from a caller that is
    # not a configured relay (a relay hands a learner's statement on, and may do so again).
    _TRUNK_SUBMIT_STATEMENTS_TRACKED = 131072

    def _trunk_submit_statement_first_use(self, addr: str, verifier, statement) -> bool:
        """True (and remembered) when this signed statement has not begun an upload at this relay
        inside the freshness window; False when it has.  Called only for an authenticated,
        admitted caller.  ``statement`` is the key of the VERIFIED statement
        (``trunk_submit_precheck.statement_replay_key``: the signing key and the exact message
        signed), never the header text: one statement has one key however its JSON is written.
        Bounded: a full table forgets its oldest statement
        (``trunk_env_statement_table_evictions``)."""
        if self._trunk_submit_addr_is_relay(addr):
            return True
        key = bytes(statement) if isinstance(statement, (bytes, bytearray)) else hashlib.sha256(
            str(statement).encode("utf-8", "replace")).digest()
        ttl = float(getattr(verifier, "max_skew_ms", 300_000)) / 1000.0 + 5.0
        st = self._trunk_submit_limiter()
        now = time.monotonic()
        with st["lock"]:
            seen = st["statements"]
            while seen and next(iter(seen.values())) <= now:
                seen.popitem(last=False)
            if key in seen:
                return False
            seen[key] = now + ttl
            while len(seen) > self._TRUNK_SUBMIT_STATEMENTS_TRACKED:
                seen.popitem(last=False)
                self._record("trunk_env_statement_table_evictions")
        return True

    def _trunk_submit_release(self, addr: str, claimed_pid: str) -> None:
        st = self._trunk_submit_limiter()
        with st["lock"]:
            pending = st["pending"].get(addr)
            if pending is None:
                return
            left = pending.get(claimed_pid, 0) - 1
            if left > 0:
                pending[claimed_pid] = left
            else:
                pending.pop(claimed_pid, None)
            if not pending:
                st["pending"].pop(addr, None)

    def _trunk_submit_addr(self, context) -> str:
        from mesh.runtime.backbone import trunk_egress as _egress
        try:
            peer = str(context.peer() or "")
        except Exception:  # noqa: BLE001
            peer = ""
        return _egress.caller_keys(peer, "")[-1]

    def _trunk_submit_addr_is_relay(self, addr: str) -> bool:
        """The address of a relay this relay is configured with (a mirror forwards every learner's
        offer from ONE address, after applying this same check itself): not limited by address.
        Only literal addresses are matched; a caller cannot take another host's TCP address."""
        if str(addr).startswith("relay:"):
            # not an address: the caller proved, with the signed per-call relay statement, that it
            # is a relay of the current signed relay set (_trunk_submit_caller_key)
            return True
        hosts = set()
        own = str(getattr(self, "backbone_self", "") or "")
        for ep in tuple(getattr(self, "peers", ()) or ()) + tuple(getattr(self, "backbones", ()) or ()):
            if str(ep) == own:
                continue
            host = str(ep).rsplit(":", 1)[0].strip("[]")
            if host:
                hosts.add(host)
        return bool(hosts) and addr.split(":", 2)[-1] in hosts

    def _trunk_submit_caller_key(self, context, first_frame) -> str:
        """What the per-address limits of an upload are kept by: the caller's address, or
        ``relay:<peer id>`` for a caller that proved it is a relay of the current signed relay set
        (a relay admitted while the run is up has an address no configuration names, and forwards
        every learner's offer from it).  The statement is verified only when one is presented."""
        addr = self._trunk_submit_addr(context)
        try:
            from . import relay_caller_auth as _rca

            if self._relay_caller_runtime() is not None and _rca.metadata_value(context, _rca.METADATA_KEY):
                _enforced, caller, _err = self._verify_relay_caller(context, "TrunkSubmitEnvelope", first_frame)
                if caller is not None:
                    return "relay:" + (bytes(caller).hex() if isinstance(caller, (bytes, bytearray)) else str(caller))
        except Exception:  # noqa: BLE001 - not proven: limited by address like anyone
            pass
        return addr

    def _trunk_submit_addr_over_limit(self, addr: str, claimed_pid: str) -> tuple[bool, bool]:
        """(refuse, reserved): ``reserved`` when this decision is counted as in flight for the
        address (released by the caller once it is known)."""
        if self._trunk_submit_addr_is_relay(addr):
            return False, False
        st = self._trunk_submit_limiter()
        now = time.monotonic()
        with st["lock"]:
            seen = st["admitted"].get(claimed_pid)
            if seen is not None and now - seen <= self._TRUNK_SUBMIT_ADMITTED_TTL_S:
                return False, False             # a key this relay admitted recently: not limited, not counted
            times = st["refused"].get(addr)
            while times and now - times[0] > self._TRUNK_SUBMIT_REFUSAL_WINDOW_S:
                times.popleft()
            if len(times or ()) >= self._TRUNK_SUBMIT_REFUSALS_PER_ADDR:
                return True, False
            # Checked and reserved in ONE step: the distinct keys whose decision is in flight for
            # this address are bounded too, so calls made together cannot all pass the check above
            # before the first refusal is counted.  (Counted by key: one learner's uploads for
            # many fragments at once are one key.)
            pending = st["pending"].setdefault(addr, {})
            if claimed_pid not in pending and len(pending) >= self._TRUNK_SUBMIT_PENDING_KEYS_PER_ADDR:
                if not pending:
                    st["pending"].pop(addr, None)
                return True, False
            pending[claimed_pid] = pending.get(claimed_pid, 0) + 1
            return False, True

    def _trunk_submit_note(self, addr: str, pid: str, admitted: bool) -> None:
        st = self._trunk_submit_limiter()
        now = time.monotonic()
        with st["lock"]:
            if admitted:
                st["admitted"].pop(pid, None)
                st["admitted"][pid] = now
                while len(st["admitted"]) > self._TRUNK_SUBMIT_ADMITTED_TRACKED:
                    st["admitted"].popitem(last=False)
                return
            st["admitted"].pop(pid, None)
            if self._trunk_submit_addr_is_relay(addr):
                return
            times = st["refused"].pop(addr, None) or deque(maxlen=self._TRUNK_SUBMIT_REFUSALS_PER_ADDR)
            times.append(now)
            st["refused"][addr] = times
            while len(st["refused"]) > self._TRUNK_SUBMIT_ADDRS_TRACKED:
                st["refused"].popitem(last=False)

    def _trunk_submit_precheck(self, first_frame, context) -> str:
        """'' when the first frame of an offer upload may be followed by its
        body, else the refusal.

        Where the relay's verifier requires signatures the caller is
        AUTHENTICATED AND ADMITTED here, on the first frame, in every
        admission mode (trunk_submit_precheck.py), and a first frame without a
        readable, well-formed envelope is refused here too: nothing a caller
        sends can make the relay read a body before it knows who is sending.
        Where no signatures are required (nothing is signed in such a run) a
        first frame without a readable envelope is left to the parser."""
        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.backbone import trunk_submit_precheck as _tsp
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError, node_id_for_pubkey  # noqa: F401
        verifier = self._trunk_auth()
        strict = bool(getattr(verifier, "require_auth", False))
        try:
            if first_frame is None or not first_frame.HasField("header"):
                return "malformed" if strict else ""
            header = first_frame.header
            env = json.loads(header.envelope_json)
            if not isinstance(env, dict) or "node_id" not in env or "incarnation" not in env:
                return "malformed" if strict else ""
            if strict:
                th.check_envelope(dict(env))
        except Exception:  # noqa: BLE001
            return "malformed" if strict else ""
        addr = claimed_pid = ""
        reserved = False
        if strict:
            addr = self._trunk_submit_caller_key(context, first_frame)
            try:
                from mesh.runtime.backbone.trunk_auth import NODE_AUTH_HEADER, _extract_meta
                from mesh.wire import ids as _ids
                claimed_pid = _ids.participant_id(bytes.fromhex(str(
                    json.loads(_extract_meta(context, NODE_AUTH_HEADER) or "{}").get("pubkey_hex", ""))))
            except Exception:  # noqa: BLE001 - precheck_submit refuses it with its own reason
                claimed_pid = ""
            if claimed_pid:
                _refuse, reserved = self._trunk_submit_addr_over_limit(addr, claimed_pid)
                if _refuse:
                    self._record("trunk_env_refused_address_limit")
                    return "auth_rejected:too many refused submits from this address"
        try:
            pid = _tsp.precheck_submit(verifier, context, run_id=str(header.run_id), env_dict=env)
        except _tsp.SubmitNotAdmitted as exc:
            self._trunk_submit_note(addr, exc.pid, False)
            return f"auth_rejected:{exc}"
        except TrunkAuthError as exc:
            return f"auth_rejected:{exc}"
        finally:
            if reserved:
                self._trunk_submit_release(addr, claimed_pid)
        if strict and pid:
            self._trunk_submit_note(addr, pid, True)
            try:
                _stmt_key = _tsp.statement_replay_key(context, run_id=str(header.run_id), env_dict=env)
            except TrunkAuthError as exc:
                return f"auth_rejected:{exc}"
            if not self._trunk_submit_statement_first_use(addr, verifier, _stmt_key):
                self._record("trunk_env_statement_replay_refused")
                return "auth_rejected:this signed statement has already been used for an upload"
        return ""

    def _trunk_home_precheck(self, context, *, rpc: str, run_id: str, holder_id: int, detail: dict) -> str:
        """'' when a home's upload may be read, else the refusal: the home's
        signed header covers only fields of the first frame, so it is checked
        there, before the body is read and before a large-payload slot is taken."""
        from mesh.runtime.backbone import trunk_submit_precheck as _tsp
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        try:
            _tsp.precheck_home_rpc(
                self._trunk_auth(), context, rpc=rpc, run_id=str(run_id), holder_id=int(holder_id), detail=detail,
            )
        except TrunkAuthError as exc:
            return f"auth_rejected:{exc}"
        return ""

    @_gen_gated
    def TrunkSubmitEnvelope(self, request_iterator, context):
        """ONE learner envelope + packets -> the fragment's home (forwarded
        from a mirror). Idempotent by offer id."""
        from mesh.runtime.backbone import trunk_home as th
        from . import relay_caller_auth as _rca

        # the first frame carries the stream's header: a relay's statement binds it
        _first_frame, request_iterator = _rca.peek_first(request_iterator)
        # CALLER FIRST: everything of the caller's signed header that needs no
        # packet bytes is checked on the first frame, before the body is read
        # and before a compact frame is expanded (trunk_submit_precheck.py).
        _pre_refusal = self._trunk_submit_precheck(_first_frame, context)
        if _pre_refusal:
            self._record("trunk_env_malformed" if _pre_refusal == "malformed" else "trunk_env_auth_rejected")
            self._record("trunk_env_refused_before_body")
            return pb.TrunkEnvelopeAck(accepted=False, reason=_pre_refusal)
        cap = int(self.config.csrda_max_contrib_bytes)
        try:
            parsed = list(th.parse_envelope_stream(self._trunk_capped(request_iterator, cap)))
        except th.TrunkHomeError as exc:
            self._record("trunk_env_malformed")
            return pb.TrunkEnvelopeAck(accepted=False, reason=self._trunk_reason(exc))
        if len(parsed) != 1:
            self._record("trunk_env_malformed")
            return pb.TrunkEnvelopeAck(accepted=False, reason="malformed")
        header, packets = parsed[0]
        self._run(header.run_id)
        home = self._require_trunk_home(context)
        home._maybe_refresh_home_map(header.run_id)
        try:
            env = th.check_envelope(json.loads(header.envelope_json))
        except (ValueError, th.TrunkHomeError):
            self._record("trunk_env_malformed")
            return pb.TrunkEnvelopeAck(accepted=False, reason="malformed")
        # R2 lane fence at the home intake (and at a forwarding mirror): a
        # fenced node's trunk envelopes never enter a window.
        _fence = self._lane_fence_node(header.run_id, int(env["node_id"]))
        if _fence:
            self._record("trunk_env_lane_fenced")
            return pb.TrunkEnvelopeAck(accepted=False, reason=str(_fence))
        pkts = [(str(m.cls), str(m.kind), data) for m, data in zip(header.packets, packets)]
        # Sealed offers_stay_compact: the frames as uploaded, kept beside their expansion. Empty in
        # every other run and for an offer that carries no compact frame: nothing below changes then.
        _kept_kw: dict = {}
        if self._trunk_offer_coding_sealed(header.run_id):
            # Sealed offer_coding: a frame uploaded in the compact coding is expanded to the standard
            # frame here, before the signature, the content ids and everything after them look at it.
            # The expansion of ALL frames of one offer is bounded by the envelope limit before any
            # byte is allocated; a frame that does not expand is a malformed offer.
            from mesh.runtime.backbone import csrc_compact as _cc
            if any(_cc.is_compact(_d) for _c, _k, _d in pkts):
                # SIGNATURE FIRST: the author signed the frames as uploaded; that
                # signature is checked on the bytes received before any is expanded.
                from mesh.runtime.backbone import trunk_submit_precheck as _tsp
                from mesh.runtime.backbone.trunk_auth import TrunkAuthError as _TAE
                try:
                    _tsp.verify_wire_statement(
                        self._trunk_auth(), context, run_id=str(header.run_id), env_dict=env, wire_packets=pkts,
                    )
                except _TAE as exc:
                    self._record("trunk_env_auth_rejected")
                    self._record("trunk_env_refused_before_expand")
                    return pb.TrunkEnvelopeAck(accepted=False, reason=f"auth_rejected:{exc}")
            _uploaded = pkts
            try:
                pkts, _n_expanded, _wire_bytes = _cc.expand_offer_packets(pkts, max_total=int(home.max_envelope_bytes))
            except _cc.CompactError:
                self._record("trunk_env_compact_malformed")
                return pb.TrunkEnvelopeAck(accepted=False, reason="malformed")
            if _n_expanded and self._trunk_offers_stay_compact_sealed(header.run_id):
                # every check below still reads the expanded frames; only what is stored, copied to
                # the other relays and forwarded is the upload
                _kept_kw = {"wire_packets": _uploaded}
            if _n_expanded:
                self._record("trunk_env_frames_expanded", _n_expanded)
                self._record("trunk_env_compact_wire_bytes", _wire_bytes)
                self._record("trunk_env_compact_expanded_bytes", sum(len(_d) for _c, _k, _d in pkts))
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        try:
            auth_md = self._trunk_auth().verify_submit(
                context, run_id=header.run_id, env_dict=env, packets=pkts,
            )
        except TrunkAuthError as exc:
            self._record("trunk_env_auth_rejected")
            return pb.TrunkEnvelopeAck(accepted=False, reason=f"auth_rejected:{exc}")
        _lt_enabled = False
        try:
            _rt, _ro = self._dyn_relay_runtime_for_run(header.run_id)
            if not isinstance(_ro, dict):
                _dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
                _rt = (
                    getattr(_dyn_ctx, "relay_runtime", None)
                    if _dyn_ctx is not None
                    else getattr(self, "_dyn_runtime", None)
                )
                _ro = getattr(_rt, "ro", None) if _rt is not None else None
            if not isinstance(_ro, dict) and hasattr(self, "_sealed_run_object"):
                _ro = self._sealed_run_object()
            if isinstance(_ro, dict):
                from mesh.control import learner_tier as _LT
                _lt_enabled = _LT.is_enabled(_ro)
        except Exception:
            _lt_enabled = False
        md_map = self._context_meta_map(context)
        # The header only ASKS for the peer-replica path (no home check, no caps:
        # the sending relay applied them). It is never evidence: the caller must
        # prove it is a relay with the signed per-call statement, else refused.
        wants_peer_env = md_map.get("x-mesh-trunk-env-replica", "").strip() == "1"
        if wants_peer_env:
            _peer_refusal = self._trunk_peer_mode_refusal(
                context, rpc="TrunkSubmitEnvelope", home=home, run_id=header.run_id, message=_first_frame,
            )
            if _peer_refusal:
                self._record("trunk_env_peer_auth_rejected")
                return pb.TrunkEnvelopeAck(accepted=False, reason=_peer_refusal)
            ack = home.submit_envelope(
                header.run_id,
                env,
                pkts,
                from_peer=True,
                auth_md=auth_md,
                learner_tier_enabled=_lt_enabled,
                **_kept_kw,
            )
        elif home.is_home(env["fragment_id"]):
            # The author's verified statement stays with the stored offer in EVERY
            # mode: the home verifies the author end to end (a relay is trusted to
            # be available, not to say who wrote an update).  An offer that came
            # without a statement (a relay whose verifier requires none) passes
            # nothing, and is stored exactly as before.
            # only under the sealed key is the argument passed at all: the default call is unchanged
            _closed_kw = {"refuse_closed_round": True} if self._trunk_skip_stale_sealed(header.run_id) else {}
            ack = home.submit_envelope(
                header.run_id,
                env,
                pkts,
                auth_md=(auth_md or None),
                learner_tier_enabled=_lt_enabled,
                **_closed_kw,
                **_kept_kw,
            )
        else:
            # forwarded as uploaded under the sealed key: the home relay then does what this relay
            # just did (the author's signature over the upload, expansion, every check on the frames)
            ack = home.forward_submit(header.run_id, env, _kept_kw.get("wire_packets", pkts), metadata=auth_md)
        if ack.get("accepted"):
            self._note_progress(header.run_id, int(env["node_id"]), "trunk_envelope")
        return pb.TrunkEnvelopeAck(**ack)

    @_gen_gated
    def TrunkPullEnvelopes(self, request, context):
        """HOME syncer read: envelopes above each fragment cursor, packets
        inline. FAILED_PRECONDITION not_home for a fragment homed elsewhere."""
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        home = self._require_trunk_home(context)
        cursors = {int(c.fragment_id): int(c.since_seq) for c in request.cursors}
        md_map = self._context_meta_map(context)
        from mesh.runtime.backbone.trunk_auth import (
            TrunkAuthError,
            home_auth_claimed_holder,
        )
        # peer sync (an adopting relay reading retained envelopes): requested by
        # header, granted only to a relay that proved itself with its statement
        wants_peer_sync = md_map.get("x-mesh-trunk-peer-sync", "").strip() == "1"
        allow_peer_sync = False
        if wants_peer_sync:
            _peer_refusal = self._trunk_peer_mode_refusal(
                context, rpc="TrunkPullEnvelopes", home=home, run_id=request.run_id, message=request,
            )
            if _peer_refusal:
                self._record("trunk_pull_auth_rejected")
                context.abort(grpc.StatusCode.PERMISSION_DENIED, _peer_refusal)
                return
            allow_peer_sync = True
        else:
            # Home-only read: every learner's raw offers. The request names no
            # holder, so the holder is the one the signed header claims; the
            # signature is checked against that holder's REGISTERED key.
            try:
                self._trunk_auth().verify_home_rpc(
                    context,
                    rpc="TrunkPullEnvelopes",
                    run_id=request.run_id,
                    holder_id=home_auth_claimed_holder(context),
                    detail=th.pull_auth_detail(cursors, int(request.max_envelopes), int(request.max_bytes)),
                )
            except TrunkAuthError as exc:
                self._record("trunk_pull_auth_rejected")
                context.abort(grpc.StatusCode.PERMISSION_DENIED, f"auth_rejected:{exc}")
                return
        try:
            rows = home.pull_envelopes(
                request.run_id, cursors, max_envelopes=int(request.max_envelopes),
                max_bytes=int(request.max_bytes), allow_peer_sync=allow_peer_sync,
                # the authenticated home's own request for its live loop; never honoured on a peer read
                live_only=(not allow_peer_sync and md_map.get("x-mesh-trunk-pull-live", "").strip() == "1"),
            )
        except th.NotHome as exc:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION, f"not_home:{exc.fragment_id}:{exc.home}",
            )
            return
        for row in rows:
            packets = [(c, k, data) for c, k, _cid, data in row["packets"]]
            yield from th.envelope_frames(
                request.run_id, row["envelope"], packets, seq=int(row["seq"]),
            )

    @_gen_gated
    def TrunkPublishVersion(self, request_iterator, context):
        """The home syncer's record + blob, by phase (backbone.proto); the
        commit order and the lease CAS are enforced in TrunkHome. Forwarded
        to the home from a mirror; phase "mirror" is the home's push of a
        committed record to a peer (installed, never committed)."""
        from mesh.runtime.backbone import trunk_home as th
        from . import relay_caller_auth as _rca

        _first, request_iterator = _rca.peek_first(request_iterator)
        try:
            _h0 = _first.header if (_first is not None and _first.HasField("header")) else None
        except Exception:  # noqa: BLE001
            _h0 = None
        # Where the relay's verifier requires signatures, EVERY first frame is decided here: one that
        # carries no header, an unknown phase, or a record that cannot be read is refused before the
        # blob (it used to be "left to the parser", which read the blob first).
        _strict0 = bool(getattr(self._trunk_auth(), "require_auth", False))
        _why0 = ""
        if _h0 is None:
            _why0 = "malformed" if _strict0 else ""
        else:
            _ph0 = str(_h0.phase or "")
            if _ph0 == "blob":
                _why0 = self._trunk_home_precheck(
                    context, rpc="TrunkPublishVersion", run_id=_h0.run_id, holder_id=int(_h0.holder_id),
                    detail={"phase": "blob", "fragment_id": int(_h0.fragment_id), "version": int(_h0.version),
                            "blob_cid": str(_h0.blob_cid)},
                )
            elif _ph0 in ("", "record", "commit", "stage_commit", "mirror"):
                try:
                    _rec0 = th.check_record(json.loads(_h0.record_json))
                except (ValueError, th.TrunkHomeError):
                    _rec0 = None                         # the parser refuses it as malformed
                if _rec0 is None:
                    _why0 = "malformed" if _strict0 else ""
                elif _ph0 != "mirror":
                    _why0 = self._trunk_home_precheck(
                        context, rpc="TrunkPublishVersion", run_id=_h0.run_id, holder_id=int(_h0.holder_id),
                        detail={"phase": _ph0, "fragment_id": int(_rec0["fragment_id"]),
                                "version": int(_rec0["version"]), "blob_cid": str(_rec0.get("blob_cid", ""))},
                    )
                elif _strict0:
                    # A mirrored record: the home's record proof is verified HERE, on the first
                    # frame (it covers the record, which is in this frame), before the blob is read.
                    # A record proof is public (every reader is handed it), so it says who wrote the
                    # record, not who is calling: where the run seals a relay policy the caller must
                    # also prove it is a relay, and a record that carries no blob gets no body.
                    from mesh.runtime.backbone.trunk_auth import RECORD_SIG_HEADER, TrunkAuthError as _TAE0, _extract_meta
                    _raw0 = _extract_meta(context, RECORD_SIG_HEADER)
                    try:
                        if not _raw0:
                            raise _TAE0("mirror record missing home signature")
                        self._trunk_auth().check_record_proof(_raw0, run_id=str(_h0.run_id), rec=_rec0)
                        if not _rec0.get("blob_cid") and int(_h0.total_bytes):
                            raise _TAE0("mirror record without a blob carries a body")
                    except _TAE0 as exc:
                        _why0 = f"auth_rejected:{exc}"
                    if not _why0:
                        _enf0, _caller0, _err0 = self._verify_relay_caller(context, "TrunkPublishVersion", _first)
                        if _enf0 and _caller0 is None:
                            _why0 = "auth_rejected:relay_caller_auth:" + str(_err0 or "caller is not a relay")
            elif _strict0:
                _why0 = "malformed"                      # an unknown phase
        if _why0:
            self._record("trunk_publish_malformed" if _why0 == "malformed" else "trunk_publish_auth_rejected")
            self._record("trunk_publish_refused_before_body")
            return pb.TrunkPublishAck(accepted=False, reason=_why0)
        try:
            header, blob = th.parse_publish_stream(
                request_iterator, max_bytes=int(self.config.trunk_max_blob_bytes),
            )
        except th.TrunkHomeError as exc:
            self._record("trunk_publish_malformed")
            return pb.TrunkPublishAck(accepted=False, reason=self._trunk_reason(exc))
        self._run(header.run_id)
        home = self._require_trunk_home(context)
        home._maybe_refresh_home_map(header.run_id)
        phase = str(header.phase or "")
        holder, token = int(header.holder_id), str(header.lease_token)
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        verifier = self._trunk_auth()
        if phase == "blob":
            f, v = int(header.fragment_id), int(header.version)
            try:
                auth_md = verifier.verify_home_rpc(
                    context,
                    rpc="TrunkPublishVersion",
                    run_id=header.run_id,
                    holder_id=holder,
                    detail={"phase": "blob", "fragment_id": f, "version": v, "blob_cid": str(header.blob_cid)},
                )
            except TrunkAuthError as exc:
                self._record("trunk_publish_auth_rejected")
                return pb.TrunkPublishAck(accepted=False, reason=f"auth_rejected:{exc}")
            if home.is_home(f):
                ack = home.put_version_blob(
                    header.run_id, f, v, str(header.blob_cid), blob, term=int(header.term),
                    holder_id=holder, token=token,
                )
            else:
                ack = home.forward_publish(
                    header.run_id, None, blob, phase="blob", fragment_id=f, version=v,
                    blob_cid=str(header.blob_cid), term=int(header.term), holder_id=holder,
                    token=token, metadata=auth_md,
                )
            return pb.TrunkPublishAck(**ack)
        if phase not in ("", "record", "commit", "stage_commit", "mirror"):
            self._record("trunk_publish_malformed")
            return pb.TrunkPublishAck(accepted=False, reason="malformed")
        try:
            rec = th.check_record(json.loads(header.record_json))
        except (ValueError, th.TrunkHomeError):
            self._record("trunk_publish_malformed")
            return pb.TrunkPublishAck(accepted=False, reason="malformed")
        if phase == "mirror":
            try:
                from mesh.runtime.backbone.trunk_auth import RECORD_SIG_HEADER, _extract_meta
                raw_sig = _extract_meta(context, RECORD_SIG_HEADER)
                if raw_sig:
                    pobj = json.loads(raw_sig)
                    verifier.verify_and_store_record_proof(
                        context, run_id=header.run_id, rec=rec, holder_id=int(pobj["holder_id"]),
                    )
                elif verifier.require_auth:
                    raise TrunkAuthError("mirror record missing home signature")
            except TrunkAuthError as exc:
                self._record("trunk_publish_auth_rejected")
                return pb.TrunkPublishAck(accepted=False, reason=f"auth_rejected:{exc}")
            ack = home.install_mirror_record(header.run_id, rec, blob)
            return pb.TrunkPublishAck(**ack)
        try:
            auth_md = verifier.verify_home_rpc(
                context,
                rpc="TrunkPublishVersion",
                run_id=header.run_id,
                holder_id=holder,
                detail={
                    "phase": phase,
                    "fragment_id": int(rec["fragment_id"]),
                    "version": int(rec["version"]),
                    "blob_cid": str(rec.get("blob_cid", "")),
                },
            )
            proof_md = verifier.verify_and_store_record_proof(
                context, run_id=header.run_id, rec=rec, holder_id=holder,
            )
            fwd_md = list(auth_md) + list(proof_md)
        except TrunkAuthError as exc:
            self._record("trunk_publish_auth_rejected")
            return pb.TrunkPublishAck(accepted=False, reason=f"auth_rejected:{exc}")
        if not home.is_home(rec["fragment_id"]):
            ack = home.forward_publish(
                header.run_id, rec, blob, phase=phase, holder_id=holder, token=token, metadata=fwd_md,
            )
        elif phase == "record":
            ack = home.stage_record(header.run_id, rec, holder_id=holder, token=token)
        elif phase == "commit":
            ack = home.commit_record(header.run_id, rec, holder_id=holder, token=token)
        elif phase == "stage_commit":
            ack = home.stage_and_commit(header.run_id, rec, holder_id=holder, token=token)
        else:
            ack = home.publish(header.run_id, rec, blob, holder_id=holder, token=token)
        return pb.TrunkPublishAck(**ack)

    @_gen_gated
    def TrunkVersionState(self, request, context):
        """Reconcile: the durable outcome of (fragment, version) at the home
        (absent | uncommitted | committed); mirrors ask the home."""
        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        f, v = int(request.fragment_id), int(request.version)
        _refusal = self._trunk_private_read_refusal(
            context, rpc="TrunkVersionState", run_id=request.run_id, request=request,
            detail={"fragment_id": f, "version": v},
        )
        if _refusal:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, _refusal)
            return
        if home.is_home(f):
            state = home.version_state(request.run_id, f, v)
        else:
            try:
                state = home.forward_version_state(request.run_id, f, v)
            except Exception as exc:  # noqa: BLE001
                context.abort(grpc.StatusCode.UNAVAILABLE, f"home_unreachable:{exc}")
                return
        return pb.TrunkVersionStateResponse(**state)

    @_gen_gated
    def TrunkFetchVersion(self, request, context):
        """Committed records above since_version (+ blobs on request), then
        a head trailer. Mirrors pull through from the home first."""
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        req_limit = int(request.max_records)
        # Keep trailing metadata x-mesh-trunk-record-proofs safely under gRPC's
        # 8 KiB soft / 16 KiB hard header limit (~260 B/proof -> 24 proofs <= ~6.5 KiB).
        raw_cap = os.environ.get("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", "24").strip()
        try:
            page_cap = int(raw_cap)
        except ValueError:
            page_cap = 24
        # Where record signatures are in use a proof carries two signatures (the record and its term):
        # a page of more than RECORD_PROOF_PAGE_MAX proofs would pass the trailer limit, whatever the
        # caller asks for.
        from mesh.runtime.backbone.trunk_auth import RECORD_PROOF_PAGE_MAX as _proof_page_max
        _proof_page_max = getattr(self._trunk_auth(), "record_page_max", lambda: _proof_page_max)()   # fewer with term grants
        if getattr(self._trunk_auth(), "home_pubkeys", None) and (page_cap <= 0 or page_cap > _proof_page_max):
            page_cap = _proof_page_max
        if page_cap > 0:
            eff_limit = min(req_limit, page_cap) if req_limit > 0 else page_cap
        else:
            eff_limit = req_limit
        # The peer-sync header only asks for the mode that skips the stale-chain
        # guard; it is granted to a relay that proved itself with its signed
        # per-call statement under sealed dynamic homes, and refused otherwise.
        md_map = self._context_meta_map(context)
        allow_peer_sync = False
        if md_map.get("x-mesh-trunk-peer-sync", "").strip() == "1":
            _peer_refusal = self._trunk_peer_mode_refusal(
                context, rpc="TrunkFetchVersion", home=home, run_id=request.run_id, message=request,
            )
            if _peer_refusal:
                self._record("trunk_fetch_version_peer_auth_rejected")
                context.abort(grpc.StatusCode.PERMISSION_DENIED, _peer_refusal)
                return
            allow_peer_sync = True
        # Sealed relay_egress_budget: model bytes of blob-carrying reads are counted per caller; a caller
        # over its budget raises one alarm an hour and, under the sealed "refuse", is refused meanwhile.
        _meter = self._trunk_egress_meter(request.run_id) if (request.include_blobs and not allow_peer_sync) else None
        _caller = self._trunk_egress_caller(context) if _meter is not None else ()
        if _meter is not None:
            _why = _meter.refuse_now(_caller)
            if _why:
                _said_hooks.who(_why)
                self._record("trunk_egress_budget_refused")
                context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, _why)
                return
        try:
            records, head = home.records_since(
                request.run_id, int(request.fragment_id), int(request.since_version),
                limit=eff_limit, include_blobs=bool(request.include_blobs),
                allow_peer_sync=allow_peer_sync,
            )
        except th.MirrorRegressed as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"mirror_regressed:{exc}")
            return
        # signed_terms: the page ends before the record of a third term (each term's records go out with
        # that term's grant, two grants a page); unchanged without the key
        records = getattr(self._trunk_auth(), "page_within_grants", lambda r: r)(records)
        if _meter is not None:
            _served = sum(len(r["blob"]) for r in records if r.get("blob") is not None)
            if _served:
                # checked and counted in one step, before a byte is sent: reads in
                # flight together cannot all pass a check made before any was counted
                _why = _meter.admit(_caller, _served)
                if _why:
                    _said_hooks.who(_why)
                    self._record("trunk_egress_budget_refused")
                    context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, _why)
                    return
                self._record("trunk_egress_metered_bytes", _served)
        if request.include_blobs and any(r.get("blob") is not None for r in records):
            # Sealed transport_security.content_keys: a reader that is not a proven relay or home gets each
            # blob as a sealed envelope, named by the envelope's own content id (the signed record keeps the
            # plaintext id, which the reader checks after opening). None without the key: served as stored.
            from . import sealed_serve as _sealed_serve
            _sealed = _sealed_serve.serve_mode(
                self, context, rpc="TrunkFetchVersion", run_id=request.run_id, request=request,
                detail={"fragment_id": int(request.fragment_id), "since_version": int(request.since_version)})
            if _sealed is not None:
                _sealed_out = []
                for _r in records:
                    if _r.get("blob") is not None:
                        _env, _env_cid = _sealed_serve.seal_or_abort(
                            _sealed[0], context, _sealed_serve.KIND_VERSION, str(_r["blob_cid"]), _r["blob"], _sealed[1])
                        _r = {**_r, "blob": _env, "blob_cid": _env_cid, "blob_bytes": len(_env)}
                    _sealed_out.append(_r)
                records = _sealed_out
        proofs = self._trunk_auth().proofs_for_records(request.run_id, [r["record"] for r in records])
        if proofs and hasattr(context, "set_trailing_metadata"):
            from mesh.runtime.backbone.trunk_auth import RECORD_PROOFS_TRAILER
            context.set_trailing_metadata([
                (RECORD_PROOFS_TRAILER, json.dumps(proofs, sort_keys=True, separators=(",", ":")))
            ])
        yield from th.version_items(records, head)

    @_gen_gated
    def TrunkHead(self, request, context):
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        try:
            _stale_ok = False
            if getattr(home, "stale_head_when_home_silent", False):   # sealed outage.start_relay_majority only
                try:
                    _stale_ok = any(str(k) == th.TrunkHome.STALE_HEAD_OK_METADATA
                                    for k, _v in (context.invocation_metadata() or ()))
                except Exception:  # noqa: BLE001 - no metadata: the caller did not ask
                    _stale_ok = False
            _head = home.head(request.run_id, int(request.fragment_id),
                protocol_revision=int(request.protocol_revision),
                successor_config_sha256=str(request.successor_config_sha256),
                **({"stale_if_home_silent": True} if _stale_ok else {}))
            self._trunk_head_grants(context, [(int(request.fragment_id), int(_head.get("term", 0)))])
            return pb.TrunkHeadResponse(**_head)
        except th.MirrorRegressed as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"mirror_regressed:{exc}")

    @_gen_gated
    def TrunkBatchHead(self, request, context):
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        self._refuse_unknown_fragments(context, request.fragment_ids)
        home = self._require_trunk_home(context)
        try:
            heads = home.batch_head(
                request.run_id,
                [int(f) for f in request.fragment_ids],
                protocol_revision=int(request.protocol_revision),
                successor_config_sha256=str(request.successor_config_sha256),
            )
            entries = [
                pb.TrunkFragmentHeadEntry(fragment_id=int(fid), head=pb.TrunkHeadResponse(**info))
                for fid, info in sorted(heads.items())
            ]
            self._trunk_head_grants(context, [(int(fid), int(info.get("term", 0))) for fid, info in heads.items()])
            return pb.TrunkBatchHeadResponse(entries=entries)
        except th.MirrorRegressed as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"mirror_regressed:{exc}")

    def _trunk_head_grants(self, context, heads) -> None:
        """Sealed legacy_trunk_home.signed_terms: the validators' grant of a head's term rides in the
        reply's trailer (RelayTrunkAuthVerifier.head_grant_metadata bounds it). Nothing without the key."""
        try:
            md = getattr(self._trunk_auth(), "head_grant_metadata", lambda _h: [])(heads)
            if md and hasattr(context, "set_trailing_metadata"):
                context.set_trailing_metadata(md)
        except Exception:  # noqa: BLE001 - a head is answered with or without its grant
            self._record("trunk_head_grant_errors")

    @_gen_gated
    def TrunkCheckpointState(self, request, context):
        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        version = None if int(request.version) < 0 else int(request.version)
        _refusal = self._trunk_private_read_refusal(
            context, rpc="TrunkCheckpointState", run_id=request.run_id, request=request,
            detail={"fragment_id": int(request.fragment_id), "version": int(request.version)},
        )
        if _refusal:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, _refusal)
            return
        return pb.TrunkCheckpointStateResponse(
            **home.checkpoint_state(request.run_id, int(request.fragment_id), version)
        )

    @_gen_gated
    def TrunkLeaseRelease(self, request, context):
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        home = self._require_trunk_home(context)
        frags = [int(f) for f in request.fragment_ids]
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        try:
            auth_md = self._trunk_auth().verify_home_rpc(
                context,
                rpc="TrunkLeaseRelease",
                run_id=request.run_id,
                holder_id=int(request.holder_id),
                detail={"fragments": sorted(set(frags)), "token": str(request.token)},
            )
        except TrunkAuthError as exc:
            self._record("trunk_lease_auth_rejected")
            return pb.TrunkLeaseGrant(granted=False, reason=f"auth_rejected:{exc}")
        try:
            grant = home.release_lease(request.run_id, frags, int(request.holder_id), str(request.token))
        except th.NotHome as exc:
            try:
                grant = home._stub(exc.home).TrunkLeaseRelease(
                    request, timeout=home.peer_timeout_s,
                    **({"metadata": auth_md} if auth_md else {}),
                )
                return grant
            except Exception as err:  # noqa: BLE001
                context.abort(grpc.StatusCode.UNAVAILABLE, f"home_unreachable:{err}")
                return
        return pb.TrunkLeaseGrant(**grant)

    @_gen_gated
    def TrunkFetchAbsolute(self, request, context):
        """Newest absolute at or below `version` (-1 = newest); a mirror
        pulls a newer one through from the home."""
        from mesh.control.cache_budget import relay_memory_gate
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        f = int(request.fragment_id)
        version = None if int(request.version) < 0 else int(request.version)
        if request.metadata_only:
            found = home.absolute(request.run_id, f, version, want_payload=False)
            meta = None if found is None else {**found, "fragment_id": f}
            yield from th.absolute_frames(meta, None)
            return
        _meter = self._trunk_egress_meter(request.run_id)
        _caller = self._trunk_egress_caller(context) if _meter is not None else ()
        _charged = 0
        if _meter is not None:
            # Checked and counted in ONE step, on the size the store names, before the
            # absolute is loaded: reads in flight together cannot all pass the check.
            _row = home.absolute(request.run_id, f, version, want_payload=False)
            _charged = int(_row.get("nbytes", 0) or 0) if _row is not None else 0
            _why = _meter.admit(_caller, _charged)
            if _why:
                _said_hooks.who(_why)
                self._record("trunk_egress_budget_refused")
                context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, _why)
                return
        _sent = 0
        # A read is public (no caller to check) and holds a large-payload slot for as long as its
        # reader takes: where the run signs its trunk, public reads together never hold the last
        # slot (a home's put is checked before it takes one and always finds it), one address never
        # holds all the slots readers may hold, and a reader slower than a floor rate is cut off.
        _read_slot = self._trunk_public_read_enter(context)
        if _read_slot is None:
            self._record("trunk_absolute_read_busy_refused")
            if _meter is not None and _charged:
                _meter.adjust(_caller, -_charged)
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "trunk_read_busy: every slot for public reads is held")
            return
        _read_watchdog = None
        try:
            with relay_memory_gate().admit_large_payload("TrunkFetchAbsolute"):
                found = home.absolute(
                    request.run_id, f, version, want_payload=True,
                    compose=self._trunk_install_on_turn_sealed(request.run_id),
                )
                if _read_slot and found is not None and found.get("blob") is not None:
                    _read_watchdog = threading.Timer(
                        self._TRUNK_PUBLIC_READ_GRACE_S
                        + len(found["blob"]) / float(self._TRUNK_PUBLIC_READ_FLOOR_BYTES_PER_S),
                        self._trunk_public_read_cut, args=(context,),
                    )
                    _read_watchdog.daemon = True
                    _read_watchdog.start()
                _zlevel = self._trunk_absolute_zstd_level(request.run_id, context) if found is not None else 0
                if _zlevel and found.get("blob") is not None:
                    # Sealed publication_zstd_level and a caller that asked: the absolute through zstd, in the
                    # container of zblob.py, when that is smaller. The frame header then names the container
                    # (its content id and length) so the transport's check of what arrived holds; the learner
                    # unwraps under the bound of its fragment and recomputes the digest of the state, as always.
                    # Compressed ONCE per stored absolute (and with the library the run seals), not per request.
                    _z, _zcid = self._trunk_absolute_zstd_cached(request.run_id, f, found, _zlevel)
                    if _z is not None and len(_z) < len(found["blob"]):
                        self._record("trunk_absolute_zstd_served")
                        self._record("trunk_absolute_zstd_bytes_saved", len(found["blob"]) - len(_z))
                        found = {**found, "blob": _z, "cid": _zcid, "nbytes": len(_z)}
                if found is not None and found.get("blob") is not None:
                    # Sealed transport_security.content_keys: as for a version blob, after the zstd container
                    # (compress, then seal). None without the key.
                    from . import sealed_serve as _sealed_serve
                    _sealed = _sealed_serve.serve_mode(
                        self, context, rpc="TrunkFetchAbsolute", run_id=request.run_id, request=request,
                        detail={"fragment_id": f, "version": int(request.version)})
                    if _sealed is not None:
                        _env, _env_cid = _sealed_serve.seal_or_abort(
                            _sealed[0], context, _sealed_serve.KIND_ABSOLUTE, str(found["cid"]), found["blob"], _sealed[1])
                        found = {**found, "blob": _env, "cid": _env_cid, "nbytes": len(_env)}
                if found is not None and found.get("blob") is not None:
                    _sent = len(found["blob"])
                    if _meter is not None:
                        self._record("trunk_egress_metered_bytes", _sent)
                meta = None if found is None else {**found, "fragment_id": f}
                yield from th.absolute_frames(meta, None if found is None else found["blob"])
        finally:
            if _read_watchdog is not None:
                _read_watchdog.cancel()
            self._trunk_public_read_exit(_read_slot)
            if _meter is not None and _sent != _charged:
                _meter.adjust(_caller, _sent - _charged)

    _TRUNK_PUBLIC_READ_WAIT_S = 30.0                     # as long as the large-payload gate itself waits
    _TRUNK_PUBLIC_READ_GRACE_S = 60.0
    _TRUNK_PUBLIC_READ_FLOOR_BYTES_PER_S = 256 << 10     # a reader slower than this is cut off

    def _trunk_public_read_enter(self, context):
        """'' when public reads are not limited on this relay (its verifier requires no signatures:
        behaviour as before); the caller's address when a slot for public reads was taken; None
        when none came free in time (the read is refused, to be retried)."""
        from mesh.control.cache_budget import relay_memory_gate
        if not bool(getattr(self._trunk_auth(), "require_auth", False)):
            return ""
        st = self.__dict__.get("_trunk_public_reads")
        if st is None:
            with self._trunk_lock:
                st = self.__dict__.setdefault(
                    "_trunk_public_reads", {"cond": threading.Condition(), "total": 0, "by_addr": {}})
        addr = self._trunk_submit_addr(context)
        total_cap = max(1, int(relay_memory_gate().max_concurrency()) - 1)
        addr_cap = max(1, total_cap - 1)
        deadline = time.monotonic() + self._TRUNK_PUBLIC_READ_WAIT_S
        with st["cond"]:
            while st["total"] >= total_cap or st["by_addr"].get(addr, 0) >= addr_cap:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not context.is_active():
                    return None
                st["cond"].wait(timeout=min(0.25, remaining))
            st["total"] += 1
            st["by_addr"][addr] = st["by_addr"].get(addr, 0) + 1
        return addr

    def _trunk_checkpoint_read_enter(self, context, request, fragment_id: int):
        """As ``_trunk_public_read_enter`` for a full checkpoint read; '' (no public slot) for a
        reader a sealed relay policy already checked, and for the registered home (its signed
        header for this exact read verifies)."""
        if self._relay_caller_runtime() is not None:
            return ""
        verifier = self._trunk_auth()
        if not bool(getattr(verifier, "require_auth", False)):
            return ""
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError, home_auth_claimed_holder
        try:
            verifier.verify_home_rpc(
                context, rpc="TrunkGetCheckpoint", run_id=request.run_id,
                holder_id=home_auth_claimed_holder(context),
                detail={"fragment_id": int(fragment_id), "version": int(request.version),
                        "metadata_only": bool(request.metadata_only)},
            )
            return ""
        except (TrunkAuthError, TypeError, ValueError):
            return self._trunk_public_read_enter(context)

    def _trunk_public_read_exit(self, addr) -> None:
        if not addr:
            return
        st = self.__dict__.get("_trunk_public_reads")
        if st is None:
            return
        with st["cond"]:
            st["total"] = max(0, st["total"] - 1)
            left = st["by_addr"].get(addr, 0) - 1
            if left > 0:
                st["by_addr"][addr] = left
            else:
                st["by_addr"].pop(addr, None)
            st["cond"].notify_all()

    def _trunk_public_read_cut(self, context) -> None:
        self._record("trunk_absolute_read_cut_slow_reader")
        try:
            context.cancel()
        except Exception:  # noqa: BLE001
            pass

    def _trunk_absolute_zstd_cached(self, run_id: str, fragment_id: int, found: dict, level: int):
        """``(container bytes, its content id)`` of a stored absolute through zstd at the sealed level,
        or ``(None, "")`` when the container is not smaller or cannot be written here.

        One compression per stored absolute, kept on the relay's own disk beside its store (the two
        newest per fragment), under a lock per absolute so readers that arrive together wait for one
        compression instead of each starting their own.  With a sealed ``publication_zstd_library`` the
        container is written by that library or not at all.  The file is this relay's own; what a
        learner installs is still checked against the signed digest of the state."""
        import hashlib as _hl
        from pathlib import Path as _Path

        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.trunk_syncer import zblob as _zb

        library = ""
        try:
            _rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if not isinstance(ro, dict):
                ro = self._sealed_run_object()
            lth = ro.get("legacy_trunk_home") if isinstance(ro, dict) else None
            library = str((lth or {}).get("publication_zstd_library") or "") if isinstance(lth, dict) else ""
        except Exception:  # noqa: BLE001
            library = ""
        cid = str(found.get("cid") or "")
        group = _hl.sha256(f"{run_id}|{int(fragment_id)}".encode()).hexdigest()[:16]
        name = group + "." + _hl.sha256(f"{cid}|{int(level)}|{library}".encode()).hexdigest()[:32]
        store_path = str(getattr(getattr(self, "config", None), "store_path", "") or "")
        cache_dir = (_Path(store_path).parent / "absolute_zstd_cache") if store_path else None
        locks = self.__dict__.setdefault("_trunk_abs_zstd_locks", {})
        with self._trunk_lock:
            lock = locks.get(name)
            if lock is None:
                if len(locks) > 1024:
                    locks.clear()
                lock = locks[name] = threading.Lock()
        with lock:
            path = (cache_dir / (name + ".zb")) if cache_dir is not None else None
            if path is not None:
                try:
                    raw = path.read_bytes()
                    head, _, body = raw.partition(b"\n")
                    if head == b"raw":
                        return None, ""
                    if head.startswith(b"b2:") and body:
                        os.utime(path, None)
                        self._record("trunk_absolute_zstd_cache_hits")
                        return body, head.decode("ascii")
                except FileNotFoundError:
                    pass
                except OSError:
                    path = None
            try:
                z = _zb.wrap(bytes(found["blob"]), int(level), library=library)
            except _zb.ZBlobLibraryError:
                # this host's zstd is not the sealed one: serve the absolute as stored
                self._record("trunk_absolute_zstd_library_mismatch")
                return None, ""
            self._record("trunk_absolute_zstd_compressions")
            smaller = len(z) < len(found["blob"])
            zcid = th.BlobStore.cid_of(z) if smaller else ""
            if path is not None:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
                    tmp.write_bytes((zcid.encode("ascii") + b"\n" + z) if smaller else b"raw\n")
                    os.replace(tmp, path)
                    mine = sorted(
                        (p for p in cache_dir.glob(group + ".*.zb")), key=lambda p: p.stat().st_mtime, reverse=True,
                    )
                    for stale in mine[2:]:
                        stale.unlink(missing_ok=True)
                except OSError:
                    pass
            return (z, zcid) if smaller else (None, "")

    @_gen_gated
    def TrunkPutAbsolute(self, request_iterator, context):
        """An on-demand absolute from the home syncer (replicated to the
        peers); ``replicate=false`` marks a replica leg from the home."""
        from mesh.control.cache_budget import relay_memory_gate
        from mesh.runtime.backbone import trunk_home as th
        from . import relay_caller_auth as _rca

        _first, request_iterator = _rca.peek_first(request_iterator)
        try:
            _h0 = _first.header if (_first is not None and _first.HasField("header")) else None
        except Exception:  # noqa: BLE001
            _h0 = None
        if _h0 is not None:
            _why0 = self._trunk_home_precheck(
                context, rpc="TrunkPutAbsolute", run_id=_h0.run_id, holder_id=int(_h0.holder_id),
                detail={"fragment_id": int(_h0.fragment_id), "version": int(_h0.version), "digest": str(_h0.digest)},
            )
            if _why0:
                self._record("trunk_absolute_auth_rejected")
                self._record("trunk_absolute_refused_before_body")
                return pb.TrunkAbsoluteAck(accepted=False, reason=_why0)
        elif bool(getattr(self._trunk_auth(), "require_auth", False)):
            # no header on the first frame: no caller to check, so no slot and no body
            self._record("trunk_absolute_refused_before_body")
            return pb.TrunkAbsoluteAck(accepted=False, reason="malformed")
        with relay_memory_gate().admit_large_payload("TrunkPutAbsolute"):
            try:
                header, blob = th.parse_absolute_put_stream(
                    request_iterator, max_bytes=int(self.config.trunk_max_blob_bytes),
                )
            except th.TrunkHomeError as exc:
                return pb.TrunkAbsoluteAck(accepted=False, reason=self._trunk_reason(exc))
            self._run(header.run_id)
            home = self._require_trunk_home(context)
            f = int(header.fragment_id)
            holder, token = int(header.holder_id), str(header.lease_token)
            # The home's signed header is required on EVERY leg, whatever
            # the caller-supplied ``replicate`` flag says: a replica leg
            # carries the home's own header, relayed by the home relay.
            from mesh.runtime.backbone.trunk_auth import TrunkAuthError
            try:
                auth_md = self._trunk_auth().verify_home_rpc(
                    context,
                    rpc="TrunkPutAbsolute",
                    run_id=header.run_id,
                    holder_id=holder,
                    detail={"fragment_id": f, "version": int(header.version), "digest": str(header.digest)},
                )
                if self._trunk_content_binding_required():
                    from mesh.runtime.backbone.store import BlobStore as _BlobStore
                    from mesh.runtime.backbone.trunk_auth import absolute_content_detail

                    auth_md = list(auth_md) + self._trunk_auth().verify_home_content(
                        context, rpc="TrunkPutAbsolute", run_id=header.run_id, holder_id=holder,
                        detail=absolute_content_detail(
                            f, int(header.version), str(header.digest), _BlobStore.cid_of(bytes(blob)),
                        ),
                    )
            except TrunkAuthError as exc:
                self._record("trunk_absolute_auth_rejected")
                return pb.TrunkAbsoluteAck(accepted=False, reason=f"auth_rejected:{exc}")
            try:
                if not header.replicate:
                    ack = home.put_absolute(
                        header.run_id, f, int(header.version), str(header.digest), blob,
                        term=int(header.term), replicate=False, from_peer=True,
                    )
                elif home.is_home(f):
                    ack = home.put_absolute(
                        header.run_id, f, int(header.version), str(header.digest), blob,
                        term=int(header.term), replicate=True, holder_id=holder, token=token,
                        auth_md=auth_md,
                    )
                else:
                    ack = home.forward_absolute(
                        header.run_id, f, int(header.version), str(header.digest), blob,
                        int(header.term), holder_id=holder, token=token, metadata=auth_md,
                    )
            except th.TrunkHomeError:
                return pb.TrunkAbsoluteAck(accepted=False, reason="malformed")
            return pb.TrunkAbsoluteAck(**ack)

    @_gen_gated
    def TrunkPutCheckpoint(self, request_iterator, context):
        """Replicated syncer checkpoint (payloads streamed directly to BlobStore,
        verified against the checkpoint's cids; the pub payload becomes the absolute)."""
        from mesh.control.cache_budget import relay_memory_gate
        from mesh.runtime.backbone import trunk_home as th

        from . import relay_caller_auth as _rca

        _first, request_iterator = _rca.peek_first(request_iterator)
        try:
            _h0 = _first.header if (_first is not None and _first.HasField("header")) else None
            _ck0 = th.check_checkpoint(json.loads(_h0.checkpoint_json)) if _h0 is not None else None
        except Exception:  # noqa: BLE001 - the parser refuses it as malformed
            _h0 = _ck0 = None
        if _ck0 is not None:
            _why0 = self._trunk_home_precheck(
                context, rpc="TrunkPutCheckpoint", run_id=_h0.run_id, holder_id=int(_h0.holder_id),
                detail={"fragment_id": int(_ck0["fragment_id"]), "version": int(_ck0["version"]),
                        "digest": str(_ck0.get("digest", ""))},
            )
            if _why0:
                self._record("trunk_ckpt_auth_rejected")
                self._record("trunk_ckpt_refused_before_body")
                return pb.TrunkCheckpointAck(accepted=False, reason=_why0)
        elif bool(getattr(self._trunk_auth(), "require_auth", False)):
            # A first frame without a header or with a checkpoint that cannot be read names no
            # caller to check: refused here, before a large-payload slot is taken and before the
            # body is awaited (it used to be "left to the parser", inside the slot).
            self._record("trunk_ckpt_refused_before_body")
            return pb.TrunkCheckpointAck(accepted=False, reason="malformed")
        home_for_cap = self.trunk_home()
        cap = int(home_for_cap.max_checkpoint_bytes) if home_for_cap is not None else int(self.config.trunk_max_blob_bytes)
        with relay_memory_gate().admit_large_payload("TrunkPutCheckpoint"):
            if home_for_cap is not None and getattr(home_for_cap, "store", None) is not None:
                try:
                    streamed = th.stream_checkpoint_to_blobs(
                        request_iterator, home_for_cap.store.blobs, max_bytes=cap, durable=True,
                    )
                except th.TrunkHomeError as exc:
                    return pb.TrunkCheckpointAck(accepted=False, reason=self._trunk_reason(exc))
                if streamed is None:
                    return pb.TrunkCheckpointAck(accepted=False, reason="malformed")
                header, manifest, held = streamed
                cids = [str(m["cid"]) for m in manifest]
                accepted_local = False
                try:
                    self._run(header.run_id)
                    home = self._require_trunk_home(context)
                    try:
                        ckpt = th.check_checkpoint(json.loads(header.checkpoint_json))
                    except (ValueError, th.TrunkHomeError):
                        return pb.TrunkCheckpointAck(accepted=False, reason="malformed")
                    f = int(ckpt["fragment_id"])
                    holder, token = int(header.holder_id), str(header.lease_token)
                    # Required on every leg, whatever ``replicate`` says
                    # (a replica leg carries the home's own signed header).
                    from mesh.runtime.backbone.trunk_auth import TrunkAuthError
                    try:
                        auth_md = self._trunk_auth().verify_home_rpc(
                            context,
                            rpc="TrunkPutCheckpoint",
                            run_id=header.run_id,
                            holder_id=holder,
                            detail={"fragment_id": f, "version": int(ckpt["version"]), "digest": str(ckpt.get("digest", ""))},
                        )
                        if self._trunk_checkpoint_statement_sent(context):
                            from mesh.runtime.backbone.trunk_auth import checkpoint_content_detail

                            auth_md = list(auth_md) + self._trunk_auth().verify_home_content(
                                context, rpc="TrunkPutCheckpoint", run_id=header.run_id, holder_id=holder,
                                detail=checkpoint_content_detail(
                                    ckpt, {str(m["name"]): str(m["cid"]) for m in manifest},
                                ),
                            )
                    except TrunkAuthError as exc:
                        self._record("trunk_ckpt_auth_rejected")
                        return pb.TrunkCheckpointAck(accepted=False, reason=f"auth_rejected:{exc}")
                    if not header.replicate:
                        ack = home.put_checkpoint_from_blobs(
                            header.run_id, ckpt, manifest, replicate=False, from_peer=True,
                            auth_md=auth_md,   # the replica keeps the home's signed statement too
                        )
                        accepted_local = bool(ack.get("accepted"))
                    elif home.is_home(f):
                        ack = home.put_checkpoint_from_blobs(
                            header.run_id, ckpt, manifest, replicate=True, holder_id=holder, token=token,
                            auth_md=auth_md,
                        )
                        accepted_local = bool(ack.get("accepted"))
                    else:
                        ack = home.forward_checkpoint_from_blobs(
                            header.run_id, ckpt, manifest, holder_id=holder, token=token, metadata=auth_md,
                        )
                    return pb.TrunkCheckpointAck(**ack)
                finally:
                    held.close()
                    if not accepted_local and cids:
                        try:
                            home_for_cap.store.trunk_collect_cids(cids)
                        except Exception:
                            pass

            try:
                parsed = th.parse_checkpoint_stream(request_iterator, max_bytes=cap, single=True)
            except th.TrunkHomeError as exc:
                return pb.TrunkCheckpointAck(accepted=False, reason=self._trunk_reason(exc))
            if len(parsed) != 1:
                return pb.TrunkCheckpointAck(accepted=False, reason="malformed")
            header, payloads = parsed[0]
            self._run(header.run_id)
            home = self._require_trunk_home(context)
            try:
                ckpt = th.check_checkpoint(json.loads(header.checkpoint_json))
            except (ValueError, th.TrunkHomeError):
                return pb.TrunkCheckpointAck(accepted=False, reason="malformed")
            f = int(ckpt["fragment_id"])
            holder, token = int(header.holder_id), str(header.lease_token)
            from mesh.runtime.backbone.trunk_auth import TrunkAuthError
            try:
                auth_md = self._trunk_auth().verify_home_rpc(
                    context,
                    rpc="TrunkPutCheckpoint",
                    run_id=header.run_id,
                    holder_id=holder,
                    detail={"fragment_id": f, "version": int(ckpt["version"]), "digest": str(ckpt.get("digest", ""))},
                )
                if self._trunk_checkpoint_statement_sent(context):
                    from mesh.runtime.backbone.store import BlobStore as _BlobStore
                    from mesh.runtime.backbone.trunk_auth import checkpoint_content_detail

                    auth_md = list(auth_md) + self._trunk_auth().verify_home_content(
                        context, rpc="TrunkPutCheckpoint", run_id=header.run_id, holder_id=holder,
                        detail=checkpoint_content_detail(
                            ckpt, {str(n): _BlobStore.cid_of(bytes(d)) for n, d in payloads.items()},
                        ),
                    )
            except TrunkAuthError as exc:
                self._record("trunk_ckpt_auth_rejected")
                return pb.TrunkCheckpointAck(accepted=False, reason=f"auth_rejected:{exc}")
            if not header.replicate:
                ack = home.put_checkpoint(
                    header.run_id, ckpt, payloads, replicate=False, from_peer=True,
                    auth_md=auth_md,   # the replica keeps the home's signed statement too
                )
            elif home.is_home(f):
                ack = home.put_checkpoint(
                    header.run_id, ckpt, payloads, replicate=True, holder_id=holder, token=token,
                    auth_md=auth_md,
                )
            else:
                ack = home.forward_checkpoint(
                    header.run_id, ckpt, payloads, holder_id=holder, token=token, metadata=auth_md,
                )
            return pb.TrunkCheckpointAck(**ack)

    @_gen_gated
    def TrunkGetCheckpoint(self, request, context):
        import contextlib
        from mesh.control.cache_budget import relay_memory_gate
        from mesh.runtime.backbone import trunk_home as th
        from mesh.runtime.canonical_root import canonical_json

        self._run(request.run_id)
        self._refuse_unknown_fragments(context, [request.fragment_id])
        home = self._require_trunk_home(context)
        f = int(request.fragment_id)
        version = None if int(request.version) < 0 else int(request.version)
        # Syncer state (u, r, controller): the home syncer and peer relays only.
        # The peer-sync header asks for the adopter's read (a non-home relay's
        # copy): granted only to a relay that proved itself with its signed
        # per-call statement (single use, so it is checked exactly once here).
        md_map = self._context_meta_map(context)
        allow_peer_sync = False
        if md_map.get("x-mesh-trunk-peer-sync", "").strip() == "1":
            _peer_refusal = self._trunk_peer_mode_refusal(
                context, rpc="TrunkGetCheckpoint", home=home, run_id=request.run_id, message=request,
            )
            if _peer_refusal:
                _said_hooks.who_peer(context, "TrunkGetCheckpoint")
                self._record("trunk_get_ckpt_peer_auth_rejected")
                self._record("trunk_private_read_refused")
                context.abort(grpc.StatusCode.PERMISSION_DENIED, _peer_refusal)
                return
            allow_peer_sync = True
        else:
            _refusal = self._trunk_private_read_refusal(
                context, rpc="TrunkGetCheckpoint", run_id=request.run_id, request=request,
                detail={
                    "fragment_id": f, "version": int(request.version),
                    "metadata_only": bool(request.metadata_only),
                },
            )
            if _refusal:
                context.abort(grpc.StatusCode.PERMISSION_DENIED, _refusal)
                return
            if not request.metadata_only:
                # sealed transport_security.content_keys: a checkpoint's payloads are model state with no
                # envelope form: a PROVEN relay or home only, also in a run without a relay policy
                from . import sealed_serve as _sealed_serve
                _sealed_serve.require_trusted(
                    self, context, rpc="TrunkGetCheckpoint", run_id=request.run_id, request=request,
                    detail={"fragment_id": f, "version": int(request.version), "metadata_only": False})
        if request.metadata_only:
            found = home.get_checkpoint_manifest(
                request.run_id, f, version, ensure_blobs=False, allow_peer_sync=allow_peer_sync,
            )
            if found is None:
                yield pb.TrunkCheckpointFrame(
                    header=pb.TrunkCheckpointHeader(run_id=request.run_id), payload_index=-1,
                    last=True, found=False,
                )
                return
            yield pb.TrunkCheckpointFrame(
                header=pb.TrunkCheckpointHeader(
                    run_id=request.run_id,
                    checkpoint_json=canonical_json(found["checkpoint"]).decode("utf-8"),
                    payloads=[
                        pb.TrunkPayloadMeta(name=m["name"], cid=m["cid"], nbytes=int(m["nbytes"]))
                        for m in found["manifest"]
                    ],
                    # the writing home's stored statement (see the full read below)
                    lease_token=str(found.get("content_auth", "") or ""),
                ),
                payload_index=-1, last=True, found=True,
            )
            return
        # A full read holds a large-payload slot for as long as its reader takes.  A reader that is
        # neither a proven relay nor the registered home (possible only where no relay policy is
        # sealed) is a public reader: it is held to the slots public reads may hold (see
        # TrunkFetchAbsolute), so readers that never drain cannot make a home's put wait.
        _ck_slot = "" if allow_peer_sync else self._trunk_checkpoint_read_enter(context, request, f)
        if _ck_slot is None:
            self._record("trunk_checkpoint_read_busy_refused")
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "trunk_read_busy: every slot for public reads is held")
            return
        try:
            with relay_memory_gate().admit_large_payload("TrunkGetCheckpoint"):
                found = home.get_checkpoint_manifest(
                    request.run_id, f, version, ensure_blobs=True, allow_peer_sync=allow_peer_sync,
                )
                if found is None:
                    yield pb.TrunkCheckpointFrame(
                        header=pb.TrunkCheckpointHeader(run_id=request.run_id), payload_index=-1,
                        last=True, found=False,
                    )
                    return
                with contextlib.ExitStack() as held:
                    for m in found["manifest"]:
                        held.enter_context(home.store.blobs.hold_cid(m["cid"]))
                    # The statement the writing home signed over this row and its
                    # payload ids goes back with it (in the response header's
                    # otherwise unused lease_token field): the reading home
                    # verifies it, this relay only keeps and returns it.
                    yield from th.checkpoint_frames_from_blobs(
                        request.run_id, found["checkpoint"], found["manifest"], home.store.blobs,
                        replicate=False, found=True,
                        stored_statement=str(found.get("content_auth", "") or ""),
                    )
        finally:
            self._trunk_public_read_exit(_ck_slot)

    @_gen_gated
    def TrunkRetainUntil(self, request, context):
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        home = self._require_trunk_home(context)
        f = int(request.fragment_id)
        lease = dict(holder_id=int(request.holder_id), term=int(request.term),
                     token=str(request.lease_token))
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        try:
            auth_md = self._trunk_auth().verify_home_rpc(
                context,
                rpc="TrunkRetainUntil",
                run_id=request.run_id,
                holder_id=int(request.holder_id),
                detail={"fragment_id": f, "version": int(request.version), "term": int(request.term)},
            )
        except TrunkAuthError as exc:
            self._record("trunk_retain_auth_rejected")
            return pb.TrunkRetainAck(accepted=False, reason=f"auth_rejected:{exc}")
        try:
            if home.is_home(f):
                ack = home.retain_until(request.run_id, f, int(request.version), **lease)
            else:
                ack = home.forward_retain(
                    request.run_id, f, int(request.version), metadata=auth_md, **lease,
                )
        except th.TrunkHomeError:
            return pb.TrunkRetainAck(accepted=False, reason="malformed")
        return pb.TrunkRetainAck(**ack)

    @_gen_gated
    def TrunkLease(self, request, context):
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        home = self._require_trunk_home(context)
        frags = [int(f) for f in request.fragment_ids]
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError
        try:
            auth_md = self._trunk_auth().verify_home_rpc(
                context,
                rpc="TrunkLease",
                run_id=request.run_id,
                holder_id=int(request.holder_id),
                detail={"fragments": sorted(set(frags)), "token": str(request.token)},
            )
        except TrunkAuthError as exc:
            self._record("trunk_lease_auth_rejected")
            return pb.TrunkLeaseGrant(granted=False, reason=f"auth_rejected:{exc}")
        genesis = None
        if request.genesis_json:
            try:
                genesis = {int(k): str(v) for k, v in json.loads(request.genesis_json).items()}
            except (ValueError, TypeError, AttributeError):
                return pb.TrunkLeaseGrant(granted=False, reason="malformed")
        # Sealed legacy_trunk_home.signed_terms: a home that holds the validators' grants names the
        # term it was granted; this relay runs the lease at that term when it can verify the grants for
        # every fragment, and refuses the call when it cannot (it never falls back to its own number
        # for a home that named a term). Nothing is read from the header without the key.
        _granted_term = 0
        _want_term = ""
        _term_check = getattr(self._trunk_auth(), "lease_term_granted", None)
        if callable(_term_check):
            from mesh.runtime.backbone.trunk_auth import TERM_REQUEST_HEADER as _TRH
            _want_term = str(self._context_meta_map(context).get(_TRH, "") or "").strip()
            if _want_term:
                # a header that is no number is answered like a term that was not granted, and only
                # where the key is sealed (the check answers None without it, whatever the term)
                _ok = _term_check(int(request.holder_id), frags, int(_want_term) if (
                    _want_term.isdigit() and len(_want_term) <= 16) else 0)
                if _ok is False:
                    self._record("trunk_lease_term_not_granted")
                    return pb.TrunkLeaseGrant(granted=False, reason="term_not_granted")
                if _ok is True:
                    _granted_term = int(_want_term)
                    auth_md = list(auth_md or ()) + [(_TRH, _want_term)]
        try:
            grant = home.lease(
                request.run_id, frags, int(request.holder_id), float(request.ttl_s),
                token=str(request.token), genesis=genesis,
                protocol_revision=int(request.protocol_revision),
                successor_config_sha256=str(request.successor_config_sha256),
                **({"granted_term": _granted_term} if _granted_term else {}),
            )
        except th.NotHome:
            grant = home.forward_lease(
                request.run_id, frags, int(request.holder_id), float(request.ttl_s),
                token=str(request.token), genesis=genesis,
                protocol_revision=int(request.protocol_revision),
                successor_config_sha256=str(request.successor_config_sha256),
                metadata=auth_md,
            )
        except th.TrunkHomeError:
            return pb.TrunkLeaseGrant(granted=False, reason="malformed")
        return pb.TrunkLeaseGrant(**grant)

    @_gen_gated
    def TrunkHomeFetchBlob(self, request, context):
        """cid -> bytes for CIDs the trunk-home rows of the run name
        (version blobs, absolutes, checkpoint payloads; packets at the home
        only); mirrors pull through from the home. NOT_FOUND otherwise."""
        from mesh.runtime.backbone import trunk_home as th

        self._run(request.run_id)
        home = self._require_trunk_home(context)
        cid = str(request.cid or "")
        # Serves learners' raw offer packets by id at the home: the home
        # syncer and peer relays only.
        _refusal = self._trunk_private_read_refusal(
            context, rpc="TrunkHomeFetchBlob", run_id=request.run_id, request=request, detail={"cid": cid},
        )
        if _refusal:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, _refusal)
            return
        blob = home.get_blob(request.run_id, cid) if _CID_RE.match(cid) else None
        if blob is None:
            self._record("trunk_home_blob_misses")
            context.abort(grpc.StatusCode.NOT_FOUND, f"trunk_home_blob_not_found:{cid}")
            return
        self._record("trunk_home_blob_fetches")
        self._record("trunk_home_blob_bytes", float(len(blob)))
        # Sealed transport_security.content_keys: plaintext by id only to a PROVEN relay or home (the check
        # above lets everyone through in a run without a relay policy); anyone else gets the envelope when
        # it announced sealed support and is refused by name otherwise. None without the key.
        from . import sealed_serve as _sealed_serve
        _sealed = _sealed_serve.serve_mode(
            self, context, rpc="TrunkHomeFetchBlob", run_id=request.run_id, request=request, detail={"cid": cid})
        if _sealed is not None:
            blob, _env_cid = _sealed_serve.seal_or_abort(_sealed[0], context, _sealed_serve.KIND_BLOB, cid, blob, _sealed[1])
        yield from th.blob_chunks(blob)

    def _note_step_heartbeat(self, payload: bytes) -> None:
        cadence = getattr(self, "cadence", None)
        if cadence is None:
            return
        try:
            doc = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(doc, dict) or "node" not in doc or "step" not in doc:
            return
        # Generation scoping (Review WP F P2): fleets sharing a relay (a
        # diagnostic arm next to production) must not stretch each other's
        # clocks. A relay launched with a generation ingests only rows that
        # name it (rows without a gen are accepted for compatibility).
        own_gen = os.environ.get("MESH_FLEET_GENERATION", "").strip()
        row_gen = str(doc.get("gen", "") or "").strip()
        if own_gen and row_gen and row_gen != own_gen:
            return
        try:
            cadence.note_heartbeat(
                int(doc["node"]), step_s=doc.get("step_s"), transitioning=doc.get("transitioning"),
            )
        except Exception:  # noqa: BLE001 - telemetry must never fail an ack
            return

    def _evidence_guard(self):
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        verifier = getattr(dyn_rt, "learner_verifier", None) if dyn_rt is not None else None
        if verifier is None:
            return None
        from mesh.runtime.expert_owner_host_delivery import relay_delivery_guard  # expert lane hook
        owner_host_guard = relay_delivery_guard(verifier, self._sealed_run_object(), record=self._record)
        if owner_host_guard is not None:  # only when trusted owner hosts are sealed
            return owner_host_guard
        from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard
        return LearnerEvidenceGuard(verifier)

    def _expert_scale_limits_sealed(self) -> bool:
        """The evidence size and per-sender rate limits are part of the sealed
        open-fleet expert profile, never of a relay's own configuration."""
        try:
            return bool(self._sealed_expert_lane_policy().open_fleet_sparse_fold)
        except Exception:  # noqa: BLE001
            return False

    def _check_evidence_sender_rate(self, run_id: str, sender_key: str, nbytes: int) -> bool:
        """Sliding 60s per-sender evidence rate limiter (Item 7 flood guard).
        Returns True if admitted, False if over limit."""
        # Switched on by the sealed open-fleet profile, and on EVERY run that is open to the public,
        # with the numbers of this relay's configuration (4,096 items and 512 MiB a minute unless the
        # relay was configured otherwise; 0 there means no limit): without the profile one admitted
        # sender had no rate limit at all.
        _cfg = getattr(self, "config", None) if (self._expert_scale_limits_sealed() or self._anyone_can_call()) else None
        max_items = int(getattr(_cfg, "max_evidence_items_per_sender_min", 0) or 0)
        max_bytes = int(getattr(_cfg, "max_evidence_bytes_per_sender_min", 0) or 0)
        if max_items <= 0 and max_bytes <= 0:
            return True
        lock = getattr(self, "_evidence_rate_lock", None)
        if lock is None:
            lock = self._evidence_rate_lock = threading.Lock()
        windows = getattr(self, "_evidence_sender_windows", None)
        if windows is None:
            windows = self._evidence_sender_windows = {}
        now = time.monotonic()
        cutoff = now - 60.0
        # Where anyone can call: keyed by the sender alone (the run id of a call is the caller's
        # own text, and a bucket per (run id, sender) is a fresh budget per name the sender makes
        # up), and a full table drops the sender idle longest, never an active one (that would
        # hand it a fresh budget): a new name is refused while every place is active.  Senders
        # are verified keys there.  A run that is not public keeps the rule it had.
        _public = self._anyone_can_call()
        k = str(sender_key) if _public else (str(run_id), str(sender_key))
        from collections import deque as _deque

        with lock:
            dq = windows.get(k)
            if dq is None:
                if len(windows) >= 16384:
                    if _public:
                        idle_key = min(windows, key=lambda q: windows[q][-1][0] if windows[q] else 0.0)
                        if windows[idle_key] and windows[idle_key][-1][0] >= cutoff:
                            return False
                        windows.pop(idle_key, None)
                    else:
                        # Evict oldest idle sender bucket
                        windows.pop(next(iter(windows)), None)
                dq = windows[k] = _deque()
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            if max_items > 0 and len(dq) >= max_items:
                return False
            if max_bytes > 0 and (sum(b for _t, b in dq) + int(nbytes)) > max_bytes:
                return False
            dq.append((now, int(nbytes)))
            return True

    # ---- every Deliver kind is authenticated or refused (where learners are served)
    # Kinds a relay that serves learners (it holds a learner verifier) takes on
    # Deliver.  Anything else, a kind nobody sends included, is refused at its
    # first header.  ``evidence`` (a single item) has no sender in this code
    # base and its receiver drops it: refused.
    _MAILBOX_CONTROL_KINDS = ("fold_policy_response", "epoch_nack", "repair_request", "step_heartbeat", "pubsub")
    _MAILBOX_RAP_KINDS = ("rap_contrib", "rap_consensus", "rap_window")
    # A control item is a few hundred bytes of JSON.
    _MAILBOX_CONTROL_MAX_BYTES = 1 << 20
    # Per verified sender, sliding minute.  A step heartbeat is at most a few a
    # second; the others are rare.
    _CONTROL_ITEMS_PER_SENDER_MIN = 1200
    _CONTROL_BYTES_PER_SENDER_MIN = 16 << 20
    _CONTROL_SENDERS_TRACKED = 16384

    def _mailbox_kind_class(self, kind: str) -> str:
        """'evidence', 'state', 'control', 'aggregate' or '' (not accepted)."""
        if kind == "evidence_batch":
            return "evidence"
        if kind in _STATE_KINDS:
            return "state"
        if kind in self._MAILBOX_CONTROL_KINDS:
            return "control"
        if kind == "evidence_agg":
            # A group aggregate of learner evidence (mesh/runtime/expert_agg.py).  Where the
            # expert profile seals group aggregation its own intake verifies the
            # aggregator's statement and every leaf's; where it does not, nothing would
            # check the item, so it is not accepted.
            try:
                from mesh.runtime.expert_agg import sealed_agg_policy
                from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

                env = (extract_sealed_expert_lane_config(self._sealed_run_object()) or {}).get("env") or {}
                return "aggregate" if sealed_agg_policy(env) is not None else ""
            except Exception:  # noqa: BLE001 - an unreadable or inconsistent profile seals nothing
                return ""
        # The relay-aggregated plane kinds (_MAILBOX_RAP_KINDS) are NOT accepted here:
        # they are switched on by an environment variable on the relay host, not by a
        # sealed key, and carry no sender statement.  A relay that serves learners
        # takes them only on the relay leg, from a caller that proved it is a relay.
        return ""

    def _check_control_sender_rate(self, run_id: str, sender_key: str, nbytes: int) -> bool:
        """Sliding 60 s limit of control items per verified sender (bounded table;
        a full table evicts the sender idle longest, never a sender over its limit
        in favour of a new name: a new name is refused while the table is full of
        active senders)."""
        max_items = int(self._CONTROL_ITEMS_PER_SENDER_MIN)
        max_bytes = int(self._CONTROL_BYTES_PER_SENDER_MIN)
        now = time.monotonic()
        cutoff = now - 60.0
        # Keyed by the sender alone (the run id of a call is the caller's own text).  Callers
        # WITHOUT a statement (the bounded pub/sub exception, counted by address: "addr:...")
        # have a table AND a lock of their own: any number of them fills only that table, never
        # the one the authenticated senders are counted in, and the search for the idle entry of
        # a full table (it reads every entry) is made under their own lock.
        k = str(sender_key)
        _unsigned = k.startswith("addr:")
        _table = "_control_unsigned_windows" if _unsigned else "_control_sender_windows"
        _lock_name = "_control_unsigned_rate_lock" if _unsigned else "_control_rate_lock"
        lock = self.__dict__.get(_lock_name)
        if lock is None:
            lock = self.__dict__.setdefault(_lock_name, threading.Lock())
        with lock:
            windows = self.__dict__.setdefault(_table, {})
            win = windows.get(k)
            if win is None:
                if len(windows) >= int(self._CONTROL_SENDERS_TRACKED):
                    idle_key = min(windows, key=lambda q: windows[q][0][-1][0] if windows[q][0] else 0.0)
                    idle = windows[idle_key][0]
                    if idle and idle[-1][0] >= cutoff:
                        return False
                    windows.pop(idle_key, None)
                win = windows[k] = [deque(), 0]
            dq = win[0]
            while dq and dq[0][0] < cutoff:
                win[1] -= dq.popleft()[1]
            if len(dq) >= max_items or win[1] + int(nbytes) > max_bytes:
                return False
            dq.append((now, int(nbytes)))
            win[1] += int(nbytes)
            return True

    def _unsigned_pubsub_allowed(self, header) -> bool:
        """The one item a relay serving learners of a run that is NOT open to the
        public still takes without a sender statement: a pub/sub message to a
        topic slot that names a composer id of the EXISTING tier (below the
        learner range).  Publishers of the existing tier that hold no key send
        such messages on closed fleets.  Bounded: the control size limit, and
        the control rate limit per caller address.  A message naming a
        learner's composer id needs the learner's statement.  Counted as
        ``pubsub_unsigned_accepted``.  On a PUBLIC run (``_public_run_sealed``)
        the caller refuses what this describes: there is no exception there
        (``pubsub_unsigned_refused_public_run``)."""
        from mesh.control import learner_tier as _LT

        # Topic slots are [_TOPIC_SLOT_BASE, _POLL_SHARED_SLOT_MAX) (client.topic_slot): a caller
        # with no key cannot make a mailbox for every other number up to 2**32.
        return (
            str(header.kind) == "pubsub"
            and _TOPIC_SLOT_BASE <= int(header.dest_composer) < _POLL_SHARED_SLOT_MAX
            and 0 <= int(header.composer_id) < int(_LT.TIER_COMPOSER_BASE_START)
        )

    @staticmethod
    def _peer_address_key(context) -> str:
        """The caller's address without its port (an IPv6 /64 is one address)."""
        try:
            peer = str(context.peer() or "")
        except Exception:  # noqa: BLE001
            return "unknown"
        if peer.startswith("ipv4:"):
            return peer[5:].rsplit(":", 1)[0]
        if peer.startswith("ipv6:"):
            import ipaddress
            import urllib.parse

            host = urllib.parse.unquote(peer[5:]).rsplit(":", 1)[0].strip("[]")
            try:
                return str(ipaddress.ip_network(host + "/64", strict=False).network_address) + "/64"
            except Exception:  # noqa: BLE001
                return host
        return peer[:64] or "unknown"

    def _verify_evidence_author(self, guard, header, payload_digest: bytes, *, control: bool = False):
        """Who wrote this evidence delivery, checked against the body digest given.

        ``control``: the item is a control item (``_MAILBOX_CONTROL_KINDS``), not
        evidence.  The same statements are accepted, and additionally the host
        that holds an owner slot in the signed map may sign for that slot (an
        owner host answers learners with control items; it never sends evidence).

        A relay is trusted to be available, not to say who wrote an update, and
        nobody delivers evidence without the author's signature: a learner signs
        with its key and its relay-vouched session; a member of the existing tier
        (a founding owner included) signs with its node key, and that key must be
        the key of the admitted member whose composer range holds the id the
        delivery names.  Returns ``(verified, "")`` or ``(None, refusal)``.
        ``verified`` is the learner record, or ``{"member_pubkey": key}``.
        """
        from mesh.runtime.backbone import mailbox_auth as _MA

        auth_bytes = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
        if not auth_bytes:
            return None, "missing_signed_rpc_auth"
        kind, _claimed = _MA.peek_delivery_auth(auth_bytes)
        if kind == "member":
            try:
                body = _MA.verify_member_deliver_auth(
                    auth_bytes,
                    run_id=str(header.run_id),
                    composer_id=int(header.composer_id),
                    dest_composer=int(header.dest_composer),
                    idempotency_key=str(header.idempotency_key),
                    payload_digest=bytes(payload_digest),
                )
            except _MA.MailboxAuthError as exc:
                return None, f"member:{exc}"
            signer = bytes(body["node_pubkey"])
            holder = None
            if control:
                holder = self._owner_host_slot_pubkey(str(header.run_id), int(header.composer_id)) or None
            if holder is None:
                holder = self._mailbox_member_pubkey(str(header.run_id), int(header.composer_id))
            if holder is None or bytes(holder) != signer:
                return None, "member:not_the_member_named"
            return {"member_pubkey": signer}, ""
        if guard is None:
            # a public run without the learner tier: only the statements above can be checked
            return None, "no_learner_verifier_on_this_relay"
        try:
            verified = guard.verify_signed_evidence(
                auth_bytes=auth_bytes,
                run_id=str(header.run_id),
                dest_composer=int(header.dest_composer),
                idempotency_key=str(header.idempotency_key),
                payload_digest=bytes(payload_digest),
            )
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)
        return verified, ""

    # What one mailbox stream may make a relay hold where learners are served and
    # the sealed expert profile sets no item limit (or sets 0): no item of an
    # open run is unbounded.  The sealed limits, when present, are smaller.
    _STRICT_ITEM_CEILING_BYTES = 128 * 1024 * 1024
    # ... and no header is: the text fields of an honest header are a few hundred characters (the
    # longest is an evidence idempotency key: run id, expert key, three numbers), a sender
    # statement at most 20,480 bytes.  (The text limit counts characters, as the fields are read.)
    _STRICT_HEADER_TEXT_MAX_BYTES = 2048
    _STRICT_HEADER_AUTH_MAX_BYTES = 32768

    def _state_author_before_body(self, guard, header, context, *, relayed: bool, publish: bool = False):
        """Who wrote this expert state item, decided on a header, before any body.

        Runs wherever learners are served (``guard`` is the relay's evidence
        guard).  Returns ``(refusal, claimed body digest or None, mode)``;
        ``refusal`` is '' when the body may be read.  An expert state item has a
        verifiable author in exactly these cases:

        * trusted owner hosting sealed: the statement of the slot's current
          holder at its current term (``PublishState``, and the relay-to-relay
          replication leg, which carries the same header).  Nothing else: a
          mailbox item of a state kind has no honest sender there.
        * otherwise, the sender's own statement (a member of the existing tier
          with its node key, a learner with its session), bound to this run,
          composer id, destination, idempotency key and body digest, from the
          key that holds the composer id named.
        * otherwise, where dynamic ownership epochs are sealed, the writer
          statement of that scheme on a publication into the version log
          (``PublishState`` or the replication leg); its presence is required
          here and the log's fence verifies it against the body, which is
          bounded.  A plain mailbox item is not covered by it (nothing on the
          mailbox path verifies that statement) and is refused.

        A relay's word is never an author: the replication leg is checked as
        the publication was.
        """
        from mesh.runtime.backbone import mailbox_auth as _MA

        run_id = str(header.run_id)
        dest = int(header.dest_composer)
        evl_leg = bool(relayed) and dest == _EVL_PUBLISH_SLOT
        _ro = self._sealed_run_object()
        if isinstance(_ro, dict) and str(_ro.get("run_id", "") or "") and str(_ro.get("run_id")) != run_id:
            # This relay serves ONE sealed run.  Every rule below is read from that run's sealed
            # object (owner hosting first of all): an item that names another run would be judged
            # by none of them, and an admitted learner's statement is good under any run id it
            # writes into it.
            return "state_sender_refused:not_this_relays_run", None, ""
        if self._owner_host_view(run_id) is not None:
            if not (publish or evl_leg):
                return "owner_hosting_requires_publish_state", None, ""
            why, digest = self._owner_host_publish_precheck(header, context)
            if why:
                return f"evl_fenced:{why}", None, ""
            return "", digest, "owner_host"
        auth = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
        if not auth and publish:
            auth = bytes(self._extract_writer_auth_bytes(header, context) or b"")
        if not auth:
            return "state_sender_refused:missing_signed_rpc_auth", None, ""
        if len(auth) > 4096:
            return "state_sender_refused:malformed_signed_rpc_auth", None, ""
        _akind, claimed = _MA.peek_delivery_auth(auth)
        why = "no_verifiable_author"
        if claimed is not None:
            # The forwarding relay rewrites only the destination of a publication
            # (to the log's slot); the statement was signed for the destination
            # the author addressed.
            dests = [dest] + ([_FANOUT_ALL_SLOT] if (evl_leg and dest != _FANOUT_ALL_SLOT) else [])
            if guard is None and _akind != "member":
                # no learner verifier on this relay: a learner's statement cannot be checked here
                return "state_sender_refused:no_learner_verifier_on_this_relay", None, ""
            for d in dests:
                probe = pb.Header()
                probe.CopyFrom(header)
                probe.dest_composer = int(d)
                ver, why = self._verify_evidence_author(guard, probe, claimed, control=True)
                if ver is None:
                    continue
                if not (isinstance(ver, dict) and ver.get("member_pubkey") is not None):
                    may = getattr(guard, "signer_may_name", None)
                    if not callable(may) or not may(ver, int(header.composer_id)):
                        why = f"signer_composer_mismatch:header={int(header.composer_id)}"
                        continue
                return "", bytes(claimed), "sender"
        if publish or evl_leg:
            try:
                _rt, _ro = self._dyn_relay_runtime_for_run(run_id)
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_en

                if _rt is not None and _ro is not None and _dyn_en(_ro):
                    return "", None, "writer_epoch"
            except Exception:  # noqa: BLE001 - unreadable: no author
                pass
        return f"state_sender_refused:{str(why)[:200]}", None, ""

    def _accept_mailbox(self, request_iterator, *, relayed: bool, context=None):
        header = None
        state = None
        chunks: list[bytes] = []
        received_bytes = 0
        _EV_KINDS = ("evidence", "evidence_batch")
        guard = None
        _guard_read = False
        _strict = False        # this relay serves learners: every kind is authenticated or refused, on every leg
        _state_strict = False  # ... or its run is open to the public: an expert state item needs its author
        _peer_proven = False   # the caller of a relayed leg proved it is a relay (earns availability only)
        _is_ctl = False        # the item is a control item that needs its sender's statement
        _ctl_unsigned = False  # an unsigned pub/sub message taken under its bounded exception
        _agg_author_checked = False  # a group aggregate's aggregator was verified on the first header
        _pre = None  # (auth bytes, binding, claimed body digest, verified author)
        _state_pre = None  # an expert state item where learners are served: (auth bytes, binding, claimed digest or None, mode)
        # Size limits belong to the sealed scale profile; at defaults there are none.
        if self._expert_scale_limits_sealed():
            _lim_cfg = getattr(self, "config", None)
            max_ev_bytes = int(getattr(_lim_cfg, "max_evidence_batch_bytes", 32 * 1024 * 1024) or 0)
            max_any_bytes = int(getattr(_lim_cfg, "max_mailbox_item_bytes", 128 * 1024 * 1024) or 0)
        else:
            max_ev_bytes = max_any_bytes = 0
        _first_kind = None
        for frame in request_iterator:
            if frame.HasField("header"):
                if header is None:
                    # HEADER-FIRST ADMISSION (round-2 B1+): the generation
                    # gate fires on the FIRST header, before buffering the
                    # stream body — a stale client cannot occupy memory or
                    # a worker with a payload it will never land. LAST
                    # header stays authoritative below (relay legs rewrite
                    # headers mid-stream).
                    state = self._run(frame.header.run_id)
                    _first_kind = str(frame.header.kind)
                elif str(frame.header.run_id) != state.run_id and self._only_run_served():
                    # the run was checked on the first header; a later header does not get to
                    # name another one (it would be refused at the end, after the body)
                    self._record("foreign_run_refused")
                    return pb.DeliverAck(accepted=False, error="not_this_relays_run")
                elif str(frame.header.kind) != _first_kind:
                    # One stream carries one item of one kind.  A body streamed
                    # under one kind and closed by a header of another would be
                    # measured against the wrong size limit and checked by the
                    # wrong rules.
                    self._record("mailbox_kind_changed_refused")
                    return pb.DeliverAck(accepted=False, error="header_kind_changed")
                header = frame.header
                _kind = str(header.kind)
                if not _guard_read:
                    guard = self._evidence_guard()
                    _guard_read = True
                    # A leg is a relay's only when the caller proved it is one (a
                    # sealed relay policy, or the private network rule).  Without
                    # that, "relayed" is the caller's own word and earns nothing.
                    _peer_proven = bool(relayed) and (
                        self._relay_caller_runtime() is not None or bool(getattr(self, "_vpc_only", False))
                    )
                    # A relay is trusted to be available, never for authorship: a
                    # relayed leg carries the item's header unchanged, the author's
                    # statement in it, and is checked exactly as a direct delivery.
                    # What a proven relay earns is that the limits kept per sender
                    # address do not count its legs against its own address.
                    # ... and so is every item of a run that is open to the public, whether or
                    # not its relay holds a learner verifier (``guard`` is None without the
                    # learner tier): a member of the existing tier and an owner host sign with
                    # the key the member directory or the owner host map names for the composer
                    # id; a learner's session statement cannot be checked without the verifier
                    # and is refused.  Nothing below is switched on by the learner tier alone.
                    _strict = guard is not None or self._public_run_sealed()
                    _state_strict = _strict
                    if _strict or _state_strict:
                        # Where learners are served no item is unbounded, whatever
                        # the profile seals (or fails to seal).
                        if _strict and max_ev_bytes <= 0:
                            max_ev_bytes = int(self._STRICT_ITEM_CEILING_BYTES)
                        if max_any_bytes <= 0 and (_strict or _kind in _STATE_KINDS):
                            max_any_bytes = int(self._STRICT_ITEM_CEILING_BYTES)
                _is_ctl = False
                if _strict and (
                    sum(len(getattr(header, _f, "") or "") for _f in (
                        "idempotency_key", "round_key", "kind", "dtype", "merge", "contrib_digest",
                    )) > self._STRICT_HEADER_TEXT_MAX_BYTES
                    or len(getattr(header, "signed_rpc_auth", b"") or b"") > self._STRICT_HEADER_AUTH_MAX_BYTES
                ):
                    # The mailbox remembers idempotency keys (65,536 a mailbox) and the limits
                    # below count body bytes: a header is bounded by itself.
                    self._record("mailbox_header_oversized_refused")
                    return pb.DeliverAck(accepted=False, error="header_oversized")
                if _strict:
                    # EVERY KIND IS AUTHENTICATED OR REFUSED where learners are
                    # served: a kind this relay does not know is refused here,
                    # before any of its body is read.
                    _kclass = self._mailbox_kind_class(_kind)
                    if (not _kclass and _kind == _HEAD_RESTATE_KIND and relayed
                            and int(header.dest_composer) == _EVL_PUBLISH_SLOT
                            and self._owner_host_view(str(header.run_id)) is not None):
                        # A peer's forward of a slot holder's restated heads (trusted owner hosting
                        # only, replication leg only): its author is checked on this header exactly
                        # as a forwarded publication's, and again over the body where it is kept.
                        _kclass = "state"
                    if (not _kclass and _peer_proven and self.rap is not None
                            and _kind in self._MAILBOX_RAP_KINDS):
                        # The relay-aggregated plane items are a RELAY's own (their author is
                        # the relay that sends them): taken on the relay leg from a proven
                        # relay, never from anyone else.
                        _kclass = "rap"
                    if not _kclass:
                        self._record("mailbox_kind_refused")
                        return pb.DeliverAck(accepted=False, error=f"kind_not_accepted:{_kind[:48]!r}")
                    _is_ctl = _kclass == "control"
                    if _kclass == "state":
                        # AUTHOR FIRST for expert state as for every other kind: on
                        # this header, before one byte of its body is buffered.
                        _st_auth = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
                        _st_bind = (str(header.run_id), int(header.composer_id), int(header.dest_composer),
                                    str(header.idempotency_key))
                        if _state_pre is None or _state_pre[0] != _st_auth or _state_pre[1] != _st_bind:
                            _st_why, _st_digest, _st_mode = self._state_author_before_body(
                                guard, header, context, relayed=relayed)
                            if _st_why:
                                _said_hooks.who_header(header, context)
                                self._record("state_deliver_refused_before_body")
                                if _st_why.startswith("owner_hosting_requires_publish_state"):
                                    self._record("state_deliver_refused_owner_hosting")
                                return pb.DeliverAck(accepted=False, error=_st_why)
                            _state_pre = (_st_auth, _st_bind, _st_digest, _st_mode)
                            if (_st_mode == "owner_host" and relayed and max_any_bytes == int(self._STRICT_ITEM_CEILING_BYTES)
                                    and not self._expert_scale_limits_sealed()):
                                # The replica of a holder's publication is bounded as the publication
                                # was on the relay that took it (PublishState's own ceiling), or a peer
                                # would refuse for size what the first relay accepted.
                                max_any_bytes = int(_PUBLISH_STATE_CEILING_BYTES)
                    if _kclass == "aggregate" and not _agg_author_checked:
                        # AUTHOR FIRST for a group aggregate too: the aggregator's
                        # statement (a learner's, with its session) and that it names
                        # itself are checked against the body digest the statement
                        # claims, before the body is read.  The aggregate's own intake
                        # (mesh/runtime/expert_agg.py) checks it again on the body
                        # received, the ban list, and every leaf.
                        from mesh.runtime.backbone import mailbox_auth as _MA

                        _agg_auth = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
                        _agg_why = ""
                        if not _agg_auth:
                            _agg_why = "missing_signed_rpc_auth"
                        elif guard is None:
                            _agg_why = "no_learner_verifier_on_this_relay"
                        else:
                            _agg_claimed = _MA.peek_delivery_auth(_agg_auth)[1]
                            try:
                                _agg_ver = guard.verify_signed_evidence(
                                    auth_bytes=_agg_auth, run_id=str(header.run_id),
                                    dest_composer=int(header.dest_composer),
                                    idempotency_key=str(header.idempotency_key),
                                    payload_digest=_agg_claimed if _agg_claimed is not None else bytes(32),
                                )
                                _agg_may = getattr(guard, "signer_may_name", None)
                                if callable(_agg_may) and not _agg_may(_agg_ver, int(header.composer_id)):
                                    _agg_why = "aggregator_names_another_id"
                            except Exception as exc:  # noqa: BLE001
                                _agg_why = f"aggregator_not_verified:{exc}"
                        if _agg_why:
                            self._record("aggregate_refused")
                            self._record("aggregate_refused_before_body")
                            return pb.DeliverAck(accepted=False, error=f"aggregate_refused:{_agg_why[:200]}")
                        _agg_author_checked = True
                _cap = max_ev_bytes if _kind in _EV_KINDS else max_any_bytes
                if _is_ctl:
                    _cap = min(_cap, self._MAILBOX_CONTROL_MAX_BYTES) if _cap > 0 else self._MAILBOX_CONTROL_MAX_BYTES
                if _cap > 0 and (int(header.total_bytes or 0) > _cap or received_bytes > _cap):
                    _said_hooks.who_header(header, context)
                    self._record("mailbox_oversized_refused")
                    return pb.DeliverAck(
                        accepted=False,
                        error=f"payload_oversized:declared={int(header.total_bytes)}>{_cap}",
                    )
                if (_kind in _EV_KINDS or _is_ctl) and _pre is None:
                    # AUTHOR FIRST: the signature, the session and the binding to
                    # this delivery are checked on the first header, against the
                    # body digest the signed statement itself claims, before one
                    # byte of the body is buffered or hashed.  The digest of the
                    # body received is compared with the claimed one at the end.
                    _refused = "mailbox_sender_refused" if _is_ctl else "learner_evidence_refused"
                    if _strict:
                        from mesh.runtime.backbone import mailbox_auth as _MA

                        _auth0 = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
                        if not _auth0 and _is_ctl and self._unsigned_pubsub_allowed(header):
                            if self._public_run_sealed():
                                # No exception on a run that is open to the public: authenticated
                                # senders only (a per-address limit does not bound the sum over
                                # many addresses).  Refused here, on the header, on every leg.
                                _said_hooks.who_header(header, context)
                                self._record(_refused)
                                self._record("pubsub_unsigned_refused_public_run")
                                return pb.DeliverAck(
                                    accepted=False,
                                    error=f"{_refused}:unsigned_pubsub_refused_on_a_public_run: a pubsub message "
                                          "needs its sender's statement (a member's node key, an owner host's key "
                                          "or a learner's session) on a run that is open to the public",
                                )
                            # The one exception, bounded: see _unsigned_pubsub_allowed.
                            _ctl_unsigned = True
                            _claimed = None
                        else:
                            _ctl_unsigned = False
                            if not _auth0:
                                _said_hooks.who_header(header, context)
                                self._record(_refused)
                                return pb.DeliverAck(
                                    accepted=False,
                                    error=f"{_refused}:missing_signed_rpc_auth",
                                )
                            _claimed = _MA.peek_delivery_auth(_auth0)[1]
                            # A statement that claims no digest cannot verify against
                            # any body: the guard refuses it here, with its own reason.
                            _ver0, _why0 = self._verify_evidence_author(
                                guard, header, _claimed if _claimed is not None else bytes(32), control=_is_ctl,
                            )
                            if _ver0 is None:
                                _said_hooks.who_header(header, context)
                                self._record(_refused)
                                return pb.DeliverAck(accepted=False, error=f"{_refused}:{_why0}")
                        if _claimed is not None:
                            _pre = (
                                _auth0,
                                (str(header.run_id), int(header.composer_id), int(header.dest_composer),
                                 str(header.idempotency_key)),
                                bytes(_claimed),
                                _ver0,
                            )
            if frame.payload:
                if header is None:
                    # No item starts with its body: the header names the kind,
                    # the size limit and, for evidence, the author.
                    self._record("mailbox_body_before_header_refused")
                    return pb.DeliverAck(accepted=False, error="stream carried a body before its header")
                received_bytes += len(frame.payload)
                _kind = str(header.kind)
                _cap = max_ev_bytes if _kind in _EV_KINDS else max_any_bytes
                if _is_ctl:
                    _cap = min(_cap, self._MAILBOX_CONTROL_MAX_BYTES) if _cap > 0 else self._MAILBOX_CONTROL_MAX_BYTES
                if _cap > 0 and received_bytes > _cap:
                    _said_hooks.who_header(header, context)
                    self._record("mailbox_oversized_refused")
                    return pb.DeliverAck(
                        accepted=False,
                        error=f"payload_oversized:streamed={received_bytes}>{_cap}",
                    )
                chunks.append(frame.payload)
        if header is None:
            return pb.DeliverAck(accepted=False, error="stream carried no header")
        payload = _join_and_release(chunks)
        if header.total_bytes and len(payload) != header.total_bytes:
            return pb.DeliverAck(
                accepted=False,
                error=f"truncated item: {len(payload)} != {header.total_bytes}",
            )
        if (_strict or _state_strict) and str(header.kind) in _STATE_KINDS:
            # The body received is the one the author's statement claimed (the last
            # header was checked when it arrived: a header that differs from the one
            # checked first is checked again above).
            if _state_pre is None:
                _said_hooks.who_header(header, context)
                self._record("state_deliver_refused_before_body")
                return pb.DeliverAck(accepted=False, error="state_sender_refused:no_verifiable_author")
            if _state_pre[2] is not None and hashlib.sha256(payload).digest() != _state_pre[2]:
                _said_hooks.who_header(header, context)
                self._record("state_deliver_refused_wrong_body")
                return pb.DeliverAck(
                    accepted=False, error="state_sender_refused:REFUSED_DIGEST: the body is not the one the author signed",
                )
        if str(header.kind) == "evidence_agg":  # expert lane hook: None (nothing changes) unless group aggregation is sealed
            from mesh.runtime.expert_agg import relay_accept_aggregate
            _agg_ack = relay_accept_aggregate(self, header, payload, relayed=relayed, context=context)
            if _agg_ack is not None:
                return _agg_ack
        _ev_verified = None
        _refused = "mailbox_sender_refused" if _is_ctl else "learner_evidence_refused"
        if str(header.kind) in _EV_KINDS or (_is_ctl and not _ctl_unsigned):
            if not _guard_read:
                guard = self._evidence_guard()
            if guard is not None or _strict:
                _digest = hashlib.sha256(payload).digest()
                _auth_now = bytes(getattr(header, "signed_rpc_auth", b"") or b"")
                _bind_now = (str(header.run_id), int(header.composer_id), int(header.dest_composer),
                             str(header.idempotency_key))
                if _pre is not None and _pre[0] == _auth_now and _pre[1] == _bind_now:
                    if _pre[2] != _digest:
                        _said_hooks.who_header(header, context)
                        self._record(_refused)
                        return pb.DeliverAck(
                            accepted=False,
                            error=f"{_refused}:REFUSED_DIGEST: expert evidence payload_digest mismatch",
                        )
                    _ev_verified = _pre[3]
                else:
                    # The last header differs from the one checked first (a relay
                    # leg rewrote it): the author is checked again on what will
                    # be stored.
                    _ev_verified, _why = self._verify_evidence_author(guard, header, _digest, control=_is_ctl)
                    if _ev_verified is None:
                        _said_hooks.who_header(header, context)
                        self._record(_refused)
                        return pb.DeliverAck(accepted=False, error=f"{_refused}:{_why}")
                _ver_ev = _ev_verified if not _is_ctl else None   # the transfer note below is for evidence
                _ev_pid = (
                    str(_ver_ev.get("participant_id") or "")
                    if isinstance(_ver_ev, dict)
                    else str(getattr(_ver_ev, "participant_id", "") or "")
                )
                _ev_inc = (
                    int(_ver_ev.get("incarnation") or 1)
                    if isinstance(_ver_ev, dict)
                    else int(getattr(_ver_ev, "incarnation", 1) or 1)
                )
                if _ev_pid:
                    try:
                        self._note_relay_observed_transfer(
                            str(header.run_id),
                            participant_id=_ev_pid,
                            incarnation=_ev_inc,
                            nbytes=len(payload),
                            elapsed_s=0.01,
                            grants_delta=0,
                        )
                    except Exception:
                        pass
        if str(header.kind) in ("evidence", "evidence_batch"):
            oa_ok, oa_err = self._verify_open_admission_log_anchor(str(header.run_id))
            if not oa_ok:
                self._record("evidence_refused_open_admission")
                return pb.DeliverAck(accepted=False, error=oa_err)
        if str(header.kind) in _EV_KINDS:
            sender_rate_key = f"cid:{int(header.composer_id)}"
            if _ev_verified is not None:
                # Bind the verified signer to the composer id in the header and in
                # every evidence manifest: a sender may only deliver evidence
                # that names itself.
                _member_key = _ev_verified.get("member_pubkey") if isinstance(_ev_verified, dict) else None
                v_pid = (
                    _ev_verified.get("participant_id")
                    if isinstance(_ev_verified, dict)
                    else getattr(_ev_verified, "participant_id", None)
                )
                if v_pid:
                    sender_rate_key = f"pid:{v_pid}"
                if _member_key is not None:
                    sender_rate_key = f"member:{bytes(_member_key).hex()[:32]}"

                    def may_name(_v, _cid, _key=bytes(_member_key), _run=str(header.run_id)):
                        _holder = self._mailbox_member_pubkey(_run, int(_cid))
                        return _holder is not None and bytes(_holder) == _key
                else:
                    may_name = getattr(guard, "signer_may_name", None)
                # The sender named in the header is the verified signer, for a
                # single item as for a batch; a batch is also opened and every
                # row checked.
                if callable(may_name) and not may_name(_ev_verified, int(header.composer_id)):
                    _said_hooks.who_header(header, context)
                    self._record("learner_evidence_refused")
                    self._record("evidence_signer_mismatch_refused")
                    return pb.DeliverAck(
                        accepted=False,
                        error=(
                            "learner_evidence_refused:signer_composer_mismatch:"
                            f"header={int(header.composer_id)}"
                        ),
                    )
                if callable(may_name) and str(header.kind) == "evidence_batch":
                    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
                    from mesh.runtime.federated_relora_evidence_batch import unpack_evidence_batch

                    try:
                        inner_frames = list(unpack_evidence_batch(payload))
                    except Exception as exc:
                        _said_hooks.who_header(header, context)
                        self._record("learner_evidence_refused")
                        return pb.DeliverAck(
                            accepted=False,
                            error=f"learner_evidence_refused:malformed_batch:{exc}",
                        )
                    for raw_frame in inner_frames:
                        try:
                            art = FederatedHeadEvidence.from_bytes(raw_frame)
                        except Exception as exc:
                            _said_hooks.who_header(header, context)
                            self._record("learner_evidence_refused")
                            return pb.DeliverAck(
                                accepted=False,
                                error=f"learner_evidence_refused:malformed_frame:{exc}",
                            )
                        m_cid = int(art.manifest.composer_id)
                        parts = art.manifest.participants
                        if not may_name(_ev_verified, m_cid) or (
                            parts and any(not may_name(_ev_verified, int(p)) for p in parts)
                        ):
                            _said_hooks.who_header(header, context)
                            self._record("learner_evidence_refused")
                            self._record("evidence_signer_mismatch_refused")
                            return pb.DeliverAck(
                                accepted=False,
                                error=(
                                    "learner_evidence_refused:signer_composer_mismatch:"
                                    f"manifest={m_cid},participants={list(parts)}"
                                ),
                            )
                        if not relayed and _member_key is None:
                            # Sealed owner_verify_cohort with trusted owner hosts: a learner's row for a
                            # version whose cohort it is not in is refused HERE, before it takes a place
                            # in a mailbox and a poll of the owner slot (the slot refuses it anyway).
                            _why_cohort = self._evidence_cohort_refusal(
                                str(header.run_id), art.manifest, int(header.dest_composer))
                            if _why_cohort:
                                self._record("learner_evidence_refused")
                                self._record("evidence_outside_the_cohort_refused")
                                return pb.DeliverAck(
                                    accepted=False,
                                    error=f"learner_evidence_refused:outside_the_cohort:{_why_cohort}",
                                )
            if not (relayed and _peer_proven) and not self._check_evidence_sender_rate(
                str(header.run_id), sender_rate_key, len(payload)
            ):
                self._record("evidence_flood_refused")
                return pb.DeliverAck(
                    accepted=False,
                    error=f"evidence_flood_refused:sender={sender_rate_key}",
                )
        if _is_ctl:
            # A control item: the sender named in the header is the verified
            # signer, and one sender's control items are limited per minute.
            if _ctl_unsigned:
                _ctl_key = "addr:" + self._peer_address_key(context)
            else:
                _ctl_member = _ev_verified.get("member_pubkey") if isinstance(_ev_verified, dict) else None
                if _ctl_member is not None:
                    # the member statement was verified against the holder of header.composer_id
                    _ctl_key = f"member:{bytes(_ctl_member).hex()[:32]}"
                else:
                    _ctl_may = getattr(guard, "signer_may_name", None)
                    if not callable(_ctl_may) or not _ctl_may(_ev_verified, int(header.composer_id)):
                        _said_hooks.who_header(header, context)
                        self._record("mailbox_sender_refused")
                        return pb.DeliverAck(
                            accepted=False,
                            error=f"mailbox_sender_refused:signer_composer_mismatch:header={int(header.composer_id)}",
                        )
                    _ctl_pid = (
                        _ev_verified.get("participant_id") if isinstance(_ev_verified, dict)
                        else getattr(_ev_verified, "participant_id", None)
                    )
                    _ctl_key = f"pid:{_ctl_pid}"
            if _ctl_unsigned and relayed and _peer_proven:
                pass    # counted by address at the relay that took it from its sender; this address is a relay's
            elif not self._check_control_sender_rate(str(header.run_id), _ctl_key, len(payload)):
                self._record("mailbox_control_flood_refused")
                return pb.DeliverAck(accepted=False, error=f"control_flood_refused:sender={_ctl_key[:48]}")
            if _ctl_unsigned:
                self._record("pubsub_unsigned_accepted")
        if not relayed and str(header.kind) in ("evidence", "evidence_batch"):
            # Trusted owner hosting sealed: the validator-signed owner host map ALONE decides who writes a
            # key (_owner_host_publish_fence), so evidence goes to an owner slot the map assigns and nowhere
            # else, whether or not ownership epochs are sealed beside it.  The epoch record names learners
            # that hold blocks; under owner hosting no learner writes an expert, and a row addressed to a
            # learner's composer id is refused here, never judged by the epoch record (review F3.2).
            _ev_owner_why = self._owner_host_evidence_refusal(str(header.run_id), int(header.dest_composer))
            if _ev_owner_why:
                self._record("evidence_refused_block_unowned")
                self._record("evidence_refused_" + _ev_owner_why.rsplit(":", 1)[-1])
                return pb.DeliverAck(accepted=False, error=_ev_owner_why)
            _ev_rt, _ev_ro = self._dyn_relay_runtime_for_run(str(header.run_id))
            if _ev_owner_why is None and _ev_rt is not None and _ev_ro is not None:
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled as _dyn_ev_en

                if _dyn_ev_en(_ev_ro):
                    _ev_err, _ev_ep, _ev_chain, _ev_rev, _ev_hseq = self._dyn_resolve_epoch_at_store_rev(
                        str(header.run_id), use_read_cache=True
                    )
                    if _ev_err or _ev_ep is None:
                        self._record("evidence_refused_block_unowned")
                        return pb.DeliverAck(
                            accepted=False,
                            error=f"retryable:block_unowned:{_ev_err or 'no_epoch'}",
                        )
                    _active_cids = {
                        int(b["writer_composer_id"])
                        for b in _ev_ep.blocks
                        if b["state"] == "ACTIVE"
                    }
                    if int(header.dest_composer) < 0 or int(header.dest_composer) not in _active_cids:
                        self._record("evidence_refused_block_unowned")
                        return pb.DeliverAck(
                            accepted=False,
                            error="retryable:block_unowned",
                        )
        if state is None or state.run_id != header.run_id:
            state = self._run(header.run_id)
        if str(header.kind) == "pubsub" and 0 < len(payload) <= 4096:
            # Step-heartbeat tap (WP F): the per-box period + transition
            # record feed the cadence estimator. Best effort, never on the
            # ack path's error surface.
            self._note_step_heartbeat(payload)
        fenced = (
            None
            if (relayed and int(header.dest_composer) == _EVL_PUBLISH_SLOT)
            # an item taken without its sender's statement is nobody's progress: the hung-owner
            # detector reads this clock, and a caller with no key must not be able to wind it
            # (a sender WITH a statement still can, for any node id: the id is bound to no key)
            else self._state_publish_fence(header, note_progress=not _ctl_unsigned)
        )
        if fenced is not None:
            return fenced
        if (
            not (relayed and int(header.dest_composer) == _EVL_PUBLISH_SLOT)
            and str(header.kind) in _STATE_KINDS
            and self._owner_host_view(str(header.run_id)) is not None
        ):
            # Under trusted owner hosting expert state enters only through
            # PublishState, where the slot holder's signed statement is checked,
            # and travels between relays only on the replication leg, where it
            # is checked again.  A relayed state item to any other slot has no
            # honest sender and is no exception (a relay's word is not the
            # slot holder's signature).
            self._record("state_deliver_refused_owner_hosting")
            return pb.DeliverAck(accepted=False, error="owner_hosting_requires_publish_state")
        self._touch_member(state, header.composer_id)
        dest = int(header.dest_composer)

        # EVL replication leg (EXPERT_VERSION_LOG.md §3.3): a peer relay's
        # PublishState forward. Appended to OUR log, never mailboxed,
        # never fanned, never re-forwarded. Dispatched BEFORE the fan-out
        # slot: the sentinel is a distinct pseudo-composer.
        if dest == _EVL_PUBLISH_SLOT:
            return self._accept_evl_publish(
                state, header, payload, relayed=relayed
            )

        # Hydration heads, legacy per-destination leg: the fan-out path
        # captures inside _accept_fanout; this covers the per-dest state
        # fallback so a keyframe never misses the head store by transport
        # shape. Idempotent (monotonic upsert + blob dedup), so the same
        # artifact seen once per destination costs one blob and N no-ops.
        # The EVL ingests here too (idempotent by cid): a per-destination
        # state item is a real publication whatever transport shape the
        # client chose.
        if str(header.kind) in _STATE_FRAME_KINDS and dest != _FANOUT_ALL_SLOT:
            self._capture_keyframe_heads(
                header.run_id, header.composer_id, (payload,)
            )
            self._evl_ingest(
                header.run_id, header.composer_id, (payload,)
            )

        # RAP v3 interception: contributions are consensus inputs, not mail.
        # They are handed to the coordinator (home merges; a non-home relay
        # forwards or pre-reduces) and never stored in a mailbox. Consensus
        # and window-token items ARE topic mail -- they fall through to the
        # normal topic store below -- but a pre-reducing edge relay observes
        # them on the way past to learn the current token and base.
        if header.kind == "rap_contrib":
            if self.rap is None:
                self._record("rap_refused_disabled")
                return pb.DeliverAck(
                    accepted=False,
                    error="rap_disabled: set MESH_RAP_ENABLED=1 on the relay",
                )
            return self.rap.handle_contrib(
                state, header, payload, relayed=relayed
            )
        if self.rap is not None and header.kind in (
            "rap_consensus", "rap_window"
        ):
            self.rap.observe_broadcast(state, header, payload)

        if dest == _FANOUT_ALL_SLOT:
            return self._accept_fanout(state, header, payload, relayed=relayed)

        with state.lock:
            member = state.members.get(dest)
        # Route to the region that owns the destination. A relayed item is
        # already at its home region and must never bounce again.
        # Pub/sub topics are not composers: they are broadcast logs that every
        # region must hold in full, because each subscriber reads from ITS OWN
        # regional backbone. Routing them by membership refuses them outright
        # (no member owns a topic slot), which left the fleet barrier seeing
        # only its own region -- ready:[1] here, ready:[0] there, forever.
        # Store locally AND fan out to every peer; relayed copies are never
        # re-fanned, so this terminates in one hop.
        if dest >= _TOPIC_SLOT_BASE:
            if (
                not relayed
                and len(self.backbones) > 1
                and not self._plane_home_mailbox()
            ):
                # Fan-out off the request thread. Supervisor Deliver is
                # 10s; a blocking RelayDeliver (fabric wait) ate that
                # budget and each region only ever saw its own ready:[n].
                hdr = pb.Header()
                hdr.CopyFrom(header)
                blob = payload
                for endpoint in list(self.peers):
                    _mesh_threads.Thread(
                        target=self._relay_topic_safe,
                        args=(hdr, blob, endpoint),
                        daemon=True,
                        name=f"topic-fanout-{endpoint}",
                    ).start()
            # fall through and store locally
        elif (
            not relayed
            and len(self.backbones) > 1
            and not self._plane_home_mailbox()
        ):
            if member is None:
                # Refuse rather than guess. Storing an item for an unknown
                # destination would strand it here, since its consumer polls
                # its OWN backbone -- a silent loss of real work. The client
                # retries, by which time membership has propagated.
                self._record("mailbox_unknown_destination")
                return pb.DeliverAck(
                    accepted=False,
                    error=(
                        f"composer {dest} is not registered with any known "
                        "backbone; retry after membership propagates"
                    ),
                )
            if member.region != self.region:
                now = time.monotonic()
                last = getattr(self, "_region_relay_warn_at", 0.0)
                if now - last >= 5.0:
                    self._region_relay_warn_at = now
                    logger.warning(
                        "mailbox region-relay dest=%s kind=%s %s -> %s",
                        dest,
                        header.kind,
                        self.region,
                        member.region,
                    )
                return self._relay(header, payload, member.region)
        elif not relayed and self._plane_home_mailbox():
            # Owner-region mailbox homes (mailbox_homes.py): under the
            # owner map a composer's mailbox lives on ITS region relay and
            # the client dials that relay directly. An item for a
            # composer homed elsewhere is a mis-deploy (client without the
            # map, or a map that disagrees with ours). Evidence is REFUSED
            # -- relays never forward evidence between regions; the
            # client's window requeues and the drop is greppable
            # (evidence-publish-drop) -- while the small control kinds
            # (repair_request / fold_policy_response / epoch_nack) are
            # forwarded ONCE so the owner still finds them where it
            # Polls. A relayed copy never re-routes (relayed=True above).
            home = self._mailbox_home_region(state, dest, member=member)
            if home is not None and home != self.region:
                now = time.monotonic()
                last = getattr(self, "_mailbox_home_warn_at", 0.0)
                if now - last >= 5.0:
                    self._mailbox_home_warn_at = now
                    logger.warning(
                        "mailbox home mismatch dest=%s kind=%s here=%s home=%s",
                        dest, header.kind, self.region, home,
                    )
                if str(header.kind) == "evidence_batch":
                    self._record("mailbox_home_refused")
                    return pb.DeliverAck(
                        accepted=False,
                        error=(
                            f"composer {dest} mailbox is homed on region "
                            f"{home}; this relay is {self.region} "
                            "(MESH_BACKBONE_OWNER_REGION_MAP)"
                        ),
                    )
                self._record("mailbox_home_forwarded")
                return self._relay(header, payload, home)

        # Dead-composer mailbox retirement: a dest with no liveness for
        # MESH_BACKBONE_DEAD_COMPOSER_S must not keep receiving
        # evidence_batch (2026-09-20: 188k rows / 25 GB in 10 min on a
        # plane-home relay after owner boxes died). Liveness is
        # Member.last_seen via _touch_member (Register, Poll, Deliver as
        # *sender*, Contribute, ...), not poll cadence. Topic slots and
        # the fanout/EVL sentinels are not composers. Other kinds still
        # store (then the sweeper drops non-keyframe rows).
        if dest < _TOPIC_SLOT_BASE and str(header.kind) == "evidence_batch":
            if self._evl_migrate_evidence_enabled(header.run_id):
                redirect = self._takeover_redirect_for(header.run_id, dest)
                if redirect is not None:
                    dest = int(redirect)
                    self._record("takeover_evidence_rerouted")
            retired = self._mailbox_retired_ack_error(state, dest)
            if retired is not None:
                self._record("mailbox_dead_refused")
                return pb.DeliverAck(accepted=False, error=retired)

        stored, duplicate, sequence = self._store_mailbox_item(
            state, dest, header, payload, idem_key=header.idempotency_key
        )
        if stored and self.rap is not None and header.kind == "rap_consensus":
            # Prune AFTER the replacement insert commits (Review c): pruning
            # pre-store let a delayed old retry delete the newer consensus
            # and then get dedup-blocked from reinserting anything --
            # leaving the topic with zero downloadable consensus.
            self.rap.prune_after_store(state, header)
        if duplicate:
            return pb.DeliverAck(accepted=True, duplicate=True, sequence=sequence)
        return pb.DeliverAck(accepted=True, sequence=sequence)

    def _prune_recovered_rap_consensus(self, state, box) -> None:
        """Keep-latest-per-(plane, generation) for recovered rap topics.

        Live pruning deletes durable rows too, but rows persisted before
        this change (or racing a crash) can still rehydrate superseded
        multi-MB consensus items -- re-run the supersession rule after
        reload so a restarted relay never serves a laggard a backlog.
        Independent of whether RAP is enabled at boot; ordering is strictly
        (term, seq) per (plane, generation).
        """
        from mesh.runtime.backbone.rap_server import consensus_topic_order

        latest: dict = {}
        for sequence, item in box.items.items():
            if item.header.kind != "rap_consensus":
                continue
            parsed = consensus_topic_order(str(item.header.idempotency_key))
            if parsed is None:
                continue
            scope, order = parsed
            best = latest.get(scope)
            if best is None or order > best[0]:
                latest[scope] = (order, sequence)
        if not latest:
            return
        keep_sequences = {sequence for _order, sequence in latest.values()}
        pruned = 0
        for sequence in list(box.items):
            item = box.items[sequence]
            if item.header.kind != "rap_consensus":
                continue
            if consensus_topic_order(
                str(item.header.idempotency_key)
            ) is None:
                continue
            if sequence in keep_sequences:
                continue
            box.nbytes -= len(item.payload)
            del box.items[sequence]
            pruned += 1
            if self.store is not None:
                self.store.delete_mail(
                    run_id=state.run_id,
                    composer_id=box.composer_id,
                    sequence=sequence,
                )
        if pruned:
            self._record("consensus_recovered_pruned", float(pruned))

    def _mailbox_retired_ack_error(self, state, dest: int) -> str | None:
        """Error string if ``dest`` has no liveness past the dead horizon.

        Relay liveness is ``Member.last_seen`` (monotonic), refreshed by
        ``_touch_member`` on any authenticated contact: Register (client
        renews every ``MESH_BACKBONE_REREGISTER_S``, default 180s), Poll,
        Deliver (the *sender*), Contribute, PublishState, SyncExperts,
        ClaimLease. The coordinator's degraded declaration does not reach
        this relay. A missing member is not retired -- there is no
        liveness clock, and a slow first Register must not look dead.
        ``MESH_BACKBONE_DEAD_COMPOSER_S=0`` disables.
        """
        horizon = _dead_composer_s()
        if horizon <= 0:
            return None
        dest = int(dest)
        if dest >= _TOPIC_SLOT_BASE or dest in (
            _FANOUT_ALL_SLOT, _EVL_PUBLISH_SLOT,
        ):
            return None
        with state.lock:
            member = state.members.get(dest)
        if member is None:
            return None
        silent = time.monotonic() - float(member.last_seen)
        if silent < horizon:
            return None
        return _mailbox_retired_error(dest, horizon)

    def _store_mailbox_item(
        self, state, dest: int, header, payload: bytes, *, idem_key: str
    ) -> tuple[bool, bool, int]:
        """Write one item into one composer's mailbox. Returns
        (stored, duplicate, sequence)."""
        box = state.mailbox(dest)
        with box.arrival:
            if idem_key and idem_key in box.seen_keys:
                self._record("mailbox_duplicates")
                return False, True, box.seen_keys[idem_key]
            sequence = box.next_sequence
            box.next_sequence += 1
            box.items[sequence] = MailboxItem(
                sequence=sequence,
                header=header,
                payload=payload,
                stored_at=time.monotonic(),
            )
            box.nbytes += len(payload)
            if idem_key:
                box.seen_keys[idem_key] = sequence
                while len(box.seen_keys) > self.config.mailbox_dedup_window:
                    box.seen_keys.popitem(last=False)
            self._trim_mailbox(box, run_id=state.run_id)
            topic_evicted: list[int] = []
            if int(dest) >= _TOPIC_SLOT_BASE:
                # start022 (2026-09-08): the pubsub TOPIC mailbox (step heartbeats
                # from every rank) is shared by the whole fleet on the canonical
                # relay. Left to the generic 8192-item cap it held 6.6k items
                # that 240 subscribers re-sorted under this lock on every poll:
                # the relay_d convoy. Heartbeats are ephemeral: keep a short tail.
                topic_max = self._topic_max_items()
                while len(box.items) > topic_max:
                    _seq, _old = box.items.popitem(last=False)
                    box.nbytes -= len(_old.payload)
                    topic_evicted.append(int(_seq))
            box.arrival.notify_all()
        if self.store is not None:
            # Persisted OUTSIDE the mailbox lock: a disk write must never
            # block another composer's delivery.
            try:
                self.store.put_mail(
                    run_id=header.run_id,
                    composer_id=dest,
                    sequence=sequence,
                    idem_key=idem_key,
                    kind=header.kind,
                    header=header.SerializeToString(),
                    payload=payload,
                    stored_at=time.time(),
                )
            except BaseException:
                # Not durable: withdraw the RAM twin and its dedup key so
                # the client's retry stores a FRESH row instead of being
                # answered duplicate=True for a row that never committed
                # (relaybatch review #1: the coalescer's bounded wait made
                # this path routine under an index-lock stall).
                with box.arrival:
                    live = box.items.get(sequence)
                    if live is not None and live.header is header:
                        del box.items[sequence]
                        box.nbytes -= len(live.payload)
                    if idem_key and box.seen_keys.get(idem_key) == sequence:
                        box.seen_keys.pop(idem_key, None)
                self._record("mailbox_store_failures")
                raise
            if int(dest) >= _TOPIC_SLOT_BASE:
                self._note_topic_persisted(header.run_id, int(dest), +1)
            if topic_evicted:
                # The persisted twin of the in-memory cap (2026-09-09): the
                # cap above evicted from RAM only, so the lane-home's
                # heartbeat rows outlived every cap on disk (170,777 rows,
                # +19k per hour, state.db +15 MB/h on relay_d) and each
                # restart re-read all of them just to recover a sequence.
                try:
                    removed = self.store.delete_mail_many(
                        run_id=header.run_id, composer_id=dest,
                        sequences=topic_evicted,
                    )
                except Exception:
                    logger.exception(
                        "topic mailbox evict could not drop %d durable row(s) %s/%s",
                        len(topic_evicted), header.run_id, dest,
                    )
                else:
                    self._record("mailbox_topic_evicted", float(len(topic_evicted)))
                    self._note_topic_persisted(header.run_id, int(dest), -int(removed))
        self._record("mailbox_stored")
        self._record("mailbox_bytes", float(len(payload)))
        return True, False, sequence

    @staticmethod
    def _topic_max_items() -> int:
        try:
            return max(1, int(os.environ.get("MESH_BACKBONE_TOPIC_MAX_ITEMS", "2048") or 2048))
        except ValueError:
            return 2048

    def _note_topic_persisted(self, run_id: str, dest: int, delta: int) -> None:
        """Track persisted topic-slot rows and expose the total as the
        ``mailbox_topic_persisted_rows`` gauge (a count, not a counter)."""
        with self._metrics_lock:
            table = getattr(self, "_topic_persisted_rows", None)
            if table is None:
                table = self._topic_persisted_rows = {}
            key = (str(run_id), int(dest))
            table[key] = max(0, int(table.get(key, 0)) + int(delta))
            self._metrics["mailbox_topic_persisted_rows"] = float(sum(table.values()))

    def _sweep_topic_persisted(self, run_id: str, dest: int, rows) -> None:
        """Recovery: an over-cap topic slot keeps only its newest
        ``topic_max`` persisted rows (bounded, one DELETE); the rest are
        heartbeats nobody will read again."""
        if self.store is None:
            return
        topic_max = self._topic_max_items()
        seqs = sorted(int(r["sequence"]) for r in rows)
        kept = len(seqs)
        if len(seqs) > topic_max:
            cutoff = seqs[-topic_max]
            try:
                removed = self.store.delete_mail_below(
                    run_id=run_id, composer_id=dest, sequence=cutoff,
                )
            except Exception:
                logger.exception(
                    "topic mailbox recovery sweep failed for %s/%s", run_id, dest,
                )
                removed = 0
            kept = len(seqs) - int(removed)
            if removed:
                self._record("mailbox_topic_rows_swept", float(removed))
                logger.info(
                    "topic mailbox %s/%s: swept %d persisted heartbeat row(s) "
                    "past the %d-item cap at recovery",
                    run_id, dest, removed, topic_max,
                )
        self._note_topic_persisted(run_id, dest, kept)

    def _accept_fanout(self, state, header, payload: bytes, *, relayed: bool):
        """One-upload fan-out: store for every local member except the
        sender, relay once to each peer region for theirs."""
        # WS-B F4: a `state_batch` container is unpacked HERE and stored as
        # per-artifact `state` mailbox rows, so consumers and per-destination
        # dedup see exactly the legacy shape. Capability is the SAME env on
        # both sides (deploy-coordinated): without it the batch is NACKed
        # and the client falls back to per-artifact sends.
        batch_items = None
        if header.kind == "state_batch":
            if os.environ.get("MESH_BACKBONE_STATE_BATCH", "0") != "1":
                self._record("state_batch_refused_disabled")
                return pb.DeliverAck(
                    accepted=False,
                    error=(
                        "state_batch_disabled: set MESH_BACKBONE_STATE_BATCH=1 "
                        "on the relay"
                    ),
                )
            try:
                from mesh.runtime.federated_relora_state_batch import (
                    unpack_state_batch,
                )

                batch_items = unpack_state_batch(payload)
            except Exception as exc:  # noqa: BLE001
                self._record("state_batch_unpack_failures")
                return pb.DeliverAck(
                    accepted=False,
                    error=f"state_batch_unpack_failed: {exc}",
                )
        # Hydration heads: one parse per unique upload (never per
        # destination row) -- keyframes in the batch, or the single state
        # frame, update the per-key latest-keyframe head store.
        if batch_items is not None:
            self._capture_keyframe_heads(
                header.run_id, header.composer_id,
                (frame for _idem, frame in batch_items),
            )
            # Expert Version Log ingest (EXPERT_VERSION_LOG.md §3.1): ONE
            # append per unique upload, behind the same B5 fences as the
            # head capture, never per destination row.
            self._evl_ingest(
                header.run_id, header.composer_id,
                [frame for _idem, frame in batch_items],
            )
        elif header.kind in _STATE_FRAME_KINDS:
            self._capture_keyframe_heads(
                header.run_id, header.composer_id, (payload,)
            )
            self._evl_ingest(
                header.run_id, header.composer_id, (payload,)
            )
        relay_failures = 0
        dest_split = self._plane_home_mailbox()
        if not relayed and len(self.backbones) > 1 and not dest_split:
            for endpoint in self.peers:
                try:
                    ack = self._relay_to(header, payload, endpoint)
                    if batch_items is not None and not ack.accepted:
                        # A peer relay without the flag NACKs the whole
                        # batch; surface it so the client's per-artifact
                        # fallback repairs that region.
                        relay_failures += 1
                        self._record("fanout_relay_failures")
                except Exception:  # noqa: BLE001
                    relay_failures += 1
                    self._record("fanout_relay_failures")
        sender = int(header.composer_id)
        node_level_state = (
            (header.kind in _STATE_FRAME_KINDS or batch_items is not None)
            and os.environ.get(
                "MESH_BACKBONE_NODE_LEVEL_STATE",
                "1" if os.environ.get("MESH_FABRIC", "0") == "1" else "0",
            )
            == "1"
        )
        dead_horizon = _dead_composer_s()
        now_mono = time.monotonic()
        with state.lock:
            if node_level_state:
                # D1a downlink dedup: store ONE copy per NODE (its leader =
                # lowest composer id), excluding the sender's whole node --
                # the publisher hands its node-mates the payload through
                # local shared memory. Trainers must run the shm hand-off
                # (MESH_FEDERATED_RELORA_STATE_SHM=1) whenever this is set.
                sender_node = None
                leaders: dict[int, int] = {}
                for cid, member in state.members.items():
                    if int(cid) == sender:
                        sender_node = int(member.node_id)
                for cid, member in state.members.items():
                    # Dest-split plane home: trainers all Register with
                    # MESH_BACKBONE_REGION=relay_d even when JOINing the
                    # relay_c owner / relay_m ckpt home. Filtering
                    # member.region == self.region stored 0 rows and
                    # islanded Relora (ae38 quorum nodes=1/4).
                    if (
                        not dest_split
                        and member.region != self.region
                    ):
                        continue
                    # Ejected members (§2c) receive no fanout: a vanished
                    # learner's undrained leader mailbox otherwise pins one
                    # state copy per publish until eviction (Review P1#11 —
                    # ~14 GiB across 14 dead learners at the 1 GiB budget).
                    # A healed member resumes on its next publish; the gap
                    # is repaired by the normal keyframe path.
                    if not getattr(member, "live", True):
                        continue
                    # Dead-composer mailbox retirement: last_seen past
                    # MESH_BACKBONE_DEAD_COMPOSER_S (default 600s, earlier
                    # than eject) must not refill a mailbox the sweeper
                    # just emptied.
                    if (
                        dead_horizon > 0
                        and (now_mono - float(member.last_seen))
                        >= dead_horizon
                    ):
                        continue
                    # Coordination-only members (fleet supervisors register
                    # as 900000+node_id) never poll the bulk mailbox; fanning
                    # state/evidence to them just fills an undrained mailbox
                    # to the eviction cap (~1.6GB standing + churn, observed
                    # on c32allon 2026-08-08).
                    if int(cid) >= _COORDINATION_CID_BASE:
                        continue
                    node = int(member.node_id)
                    if sender_node is not None and node == sender_node:
                        continue
                    if node not in leaders or int(cid) < leaders[node]:
                        leaders[node] = int(cid)
                local_members = sorted(leaders.values())
            else:
                local_members = sorted(
                    cid
                    for cid, member in state.members.items()
                    if (dest_split or member.region == self.region)
                    and int(cid) != sender
                    and int(cid) < _COORDINATION_CID_BASE
                    and getattr(member, "live", True)
                    and not (
                        dead_horizon > 0
                        and (now_mono - float(member.last_seen))
                        >= dead_horizon
                    )
                )
        stored = 0
        if batch_items is not None:
            # Default: keep the container packed (one mailbox row per
            # dest). Unpacking here is what blew Relay_m at C=32:
            # 5 x ~3 MiB artifacts x 32 composers sat behind a 48 KiB
            # fabric Poll budget and evicted unread. Consumers already
            # unpack `state_batch`. KEEP_PACKED=0 restores the legacy
            # per-artifact rows for mixed-version clients.
            keep_packed = os.environ.get(
                "MESH_BACKBONE_STATE_BATCH_KEEP_PACKED", "1"
            ) != "0"
            if keep_packed:
                for member_dest in local_members:
                    dest_idem = (
                        f"{header.idempotency_key}:{member_dest}"
                        if header.idempotency_key
                        else ""
                    )
                    was_stored, _dup, _seq = self._store_mailbox_item(
                        state,
                        int(member_dest),
                        header,
                        payload,
                        idem_key=dest_idem,
                    )
                    if was_stored:
                        stored += 1
            else:
                per_item_headers = []
                for item_idem, frame in batch_items:
                    item_header = pb.Header()
                    item_header.CopyFrom(header)
                    item_header.kind = "state"
                    item_header.idempotency_key = item_idem
                    item_header.total_bytes = len(frame)
                    per_item_headers.append(item_header)
                for member_dest in local_members:
                    for (item_idem, frame), item_header in zip(
                        batch_items, per_item_headers
                    ):
                        dest_idem = (
                            f"{item_idem}:{member_dest}" if item_idem else ""
                        )
                        was_stored, _dup, _seq = self._store_mailbox_item(
                            state,
                            int(member_dest),
                            item_header,
                            frame,
                            idem_key=dest_idem,
                        )
                        if was_stored:
                            stored += 1
            self._record("state_batch_deliveries")
            self._record("state_batch_rows", float(stored))
        else:
            base_idem = header.idempotency_key
            for member_dest in local_members:
                # Per-destination idempotency: each box dedupes its own copy
                # of the artifact, exactly as the legacy per-destination
                # path did.
                item_idem = f"{base_idem}:{member_dest}" if base_idem else ""
                was_stored, _dup, _seq = self._store_mailbox_item(
                    state, int(member_dest), header, payload, idem_key=item_idem
                )
                if was_stored:
                    stored += 1
        self._record("fanout_deliveries")
        self._record("fanout_stored", float(stored))
        if relay_failures:
            # A peer region never received this artifact. The ack MUST say so:
            # claiming success here silently starved whole regions of fold
            # state (2026-08-07 audit) because the publisher's fallback path
            # only engages on accepted=False. Local mailbox rows written above
            # are idempotent per destination, so the publisher's legacy
            # per-destination resend dedupes locally and repairs remotely.
            return pb.DeliverAck(
                accepted=False,
                sequence=stored,
                error=f"fanout_relay_failed:{relay_failures}",
            )
        # sequence carries the local stored count; informational only.
        return pb.DeliverAck(accepted=True, sequence=stored)

    def _relay_topic_safe(self, header, payload: bytes, endpoint: str) -> None:
        try:
            self._relay_to(header, payload, endpoint, timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            self._record("topic_fanout_failures")
            logger.warning("topic fanout to %s failed: %s", endpoint, exc)

    def _relay_to(
        self, header, payload: bytes, endpoint: str, timeout: float | None = None,
        *, grpc_only: bool = False, lane: str = "",
    ):
        """Forward one item to a specific backbone (topic fan-out)."""
        def frames():
            first = True
            for offset in range(0, max(len(payload), 1), _CHUNK):
                piece = payload[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=header, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
        ack = self._peer_stub(endpoint, grpc_only=grpc_only, lane=lane).RelayDeliver(
            frames(),
            timeout=self.config.peer_timeout_s if timeout is None else timeout,
        )
        self._record("topic_fanned_out")
        return ack

    def _relay(self, header, payload: bytes, region: str):
        target = self._endpoint_for_region(region)
        if target is None:
            return pb.DeliverAck(
                accepted=False, error=f"no backbone known for region {region}"
            )

        def frames():
            first = True
            for offset in range(0, len(payload), _CHUNK) or [0]:
                piece = payload[offset : offset + _CHUNK]
                if first:
                    yield pb.Frame(header=header, payload=piece)
                    first = False
                else:
                    yield pb.Frame(payload=piece)
            if first:
                yield pb.Frame(header=header, payload=b"")

        try:
            ack = self._peer_stub(target).RelayDeliver(
                frames(), timeout=self.config.peer_timeout_s
            )
            self._record("mailbox_relayed")
            return ack
        except grpc.RpcError as exc:
            self._record("mailbox_relay_failures")
            return pb.DeliverAck(accepted=False, error=f"relay failed: {exc.code()}")

    def _endpoint_for_region(self, region: str) -> str | None:
        return self.config.region_endpoints.get(region)

    # ---- expert owner slots on trusted hosts (mesh/runtime/expert_owner_hosts.py)
    def _owner_host_view(self, run_id: str):
        """The verified owner host map view for ``run_id`` when the sealed
        expert profile selects trusted owner hosts; None otherwise (and at
        defaults), so nothing below runs."""
        ro = self._sealed_run_object()
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return None
        cached = getattr(self, "_owner_host_view_cache", None)
        if cached is not None and cached[0] == id(ro):
            return cached[1]
        from mesh.runtime import expert_owner_hosts as _OH

        view = None
        pol = _OH.owner_hosting_policy(ro)
        if pol is not None:
            dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
            dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
            store = getattr(dyn_rt, "store", None) if dyn_rt is not None else None
            if store is None:
                store = getattr(self, "_owner_host_store", None)
            if store is not None:
                view = _OH.OwnerHostMapView(store, ro, slots=int(pol.owner_host_slots))
            else:
                # Selected but unreadable: refuse every slot rather than fall back.
                view = _OH.OwnerHostMapView(None, ro, slots=int(pol.owner_host_slots))
        self._owner_host_view_cache = (id(ro), view)
        return view

    def _evl_plan_owner_fallback(self, run_id: str, l_idx: int, e_idx: int, eff_fleet: int):
        """The owner of an expert for a sync plan's hint when the relay's records name none.
        Trusted owner hosts sealed: the expert's owner slot (expert e belongs to slot
        e % slots).  Otherwise as before: the sampling fleet size taken as the ownership
        modulus.  The sampling fleet size is not a number of owners: sealed, or under a learner
        census, it is the number of learners."""
        view = self._owner_host_view(run_id)
        if view is not None and int(view.slots) > 0:
            return int(e_idx) % int(view.slots)
        if int(eff_fleet) > 0:
            from mesh.runtime.active_assignment import physical_owner as _phys_owner

            return int(_phys_owner(int(e_idx), int(eff_fleet), layer_index=int(l_idx)))
        return None

    def _expert_census_view(self, run_id: str):
        """The verified view of the validators' learner census for ``run_id`` when the sealed
        expert profile selects it (mesh/runtime/expert_census.py); None otherwise (and at
        defaults), so nothing below runs."""
        ro = self._sealed_run_object()
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return None
        cached = getattr(self, "_expert_census_view_cache", None)
        if cached is not None and cached[0] == id(ro):
            return cached[1]
        from mesh.runtime import expert_census as _EC

        view = None
        if _EC.census_policy(ro) is not None:
            dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
            dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
            store = getattr(dyn_rt, "store", None) if dyn_rt is not None else None
            if store is None:
                store = getattr(self, "_owner_host_store", None)
            view = _EC.CensusView(store, ro)
        self._expert_census_view_cache = (id(ro), view)
        return view

    def _expert_census_item(self, run_id: str, md_dict: dict):
        """The census record to put at the head of a ``SyncExperts`` answer: the stored bytes
        (validator quorum included) when the reader said which epoch it holds and this relay
        holds a newer one; else None.  The reader verifies it with its own run object."""
        from mesh.runtime import expert_census as _EC

        known = md_dict.get(_EC.REQUEST_METADATA_KEY)
        if known is None:
            return None
        view = self._expert_census_view(run_id)
        if view is None:
            return None
        cur = view.current()
        try:
            known_epoch = int(known)
        except ValueError:
            known_epoch = 0
        raw = view.raw()
        if not raw or int(cur.epoch) <= known_epoch:
            return None
        self._record("evl_census_served")
        return pb.ServeItem(wire_key="", kind=_EC.KIND_CENSUS, cid="", base_version=0, new_version=int(cur.epoch),
                            new_checksum="", nbytes=len(raw), inline=True, payload=raw, url="")

    def _expert_census_plan_fleet(self, run_id: str) -> int:
        """Under a sealed census: the fleet size at which the plan's cohort hint (which versions
        a reader gets without the staleness wait) draws the census's first cohort; 0 otherwise
        or while no census was issued."""
        view = self._expert_census_view(run_id)
        if view is None:
            return 0
        from mesh.runtime import expert_census as _EC

        cur = view.current()
        rule = _EC.census_policy(self._sealed_run_object())
        if rule is None or cur.epoch <= 0:
            return 0
        return max(2, (int(cur.learners) * 1000 + rule.oversample_milli - 1) // rule.oversample_milli + 1)

    def _owner_host_slot_pubkey(self, run_id: str, composer_id: int) -> bytes | None:
        """Key of the host holding owner slot ``composer_id`` (b"" when the
        slot has no holder); None when ``composer_id`` is not an owner slot."""
        view = self._owner_host_view(run_id)
        if view is None or not 0 <= int(composer_id) < int(view.slots):
            return None
        holder, _term = view.current().holder(int(composer_id))
        return bytes(holder)

    def _owner_host_evidence_refusal(self, run_id: str, dest_composer: int) -> str | None:
        """Where evidence may go when trusted owner hosting is sealed.  None: it is not sealed for this
        run (the existing rules judge the row).  "": ``dest_composer`` is an owner slot the
        validator-signed map assigns.  Otherwise the refusal: a slot the map gives to nobody, or a
        destination that is no owner slot at all (a learner's composer id: no learner writes an expert
        under owner hosting, whatever an ownership epoch record says)."""
        view = self._owner_host_view(run_id)
        if view is None:
            return None
        if not 0 <= int(dest_composer) < int(view.slots):
            return "retryable:block_unowned:not_an_owner_slot"
        holder, _term = view.current().holder(int(dest_composer))
        return "" if bytes(holder) else "retryable:block_unowned:owner_slot_unassigned"

    def _owner_host_register_check(self, request, context) -> str | None:
        """None: not an owner slot (existing rules apply). '': the caller is the
        slot's holder. Otherwise the refusal reason."""
        holder = self._owner_host_slot_pubkey(str(request.run_id), int(request.composer_id))
        if holder is None:
            return None
        from mesh.runtime.backbone import mailbox_auth as _MA

        auth = None
        try:
            for k, v in context.invocation_metadata() or ():
                if str(k).lower() == _MA.POLL_AUTH_METADATA_KEY and v:
                    auth = bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("latin-1")
                    break
        except Exception:  # noqa: BLE001
            auth = None
        try:
            parsed = _MA.verify_mailbox_poll_auth(
                auth, run_id=str(request.run_id), composer_id=int(request.composer_id),
                cursor=_MA.REGISTER_CURSOR, ack_through=0,
            )
        except _MA.MailboxAuthError as exc:
            return f"owner_slot_register_refused:{exc}"
        if not holder or bytes(parsed["node_pubkey"]) != bytes(holder):
            return "owner_slot_register_refused:not_slot_holder"
        return ""

    def _owner_host_publish_fence(
        self, run_id: str, composer_id: int, fields: dict, *, payload: bytes, auth_raw: bytes | None
    ) -> str | None:
        """Under trusted owner hosting the map alone decides who may write a
        key: the publisher must be the slot of the key, hold it in the signed
        map and sign at the slot's current term.  None when the mode is off."""
        view = self._owner_host_view(run_id)
        if view is None:
            return None
        from mesh.runtime import expert_owner_hosts as _OH

        slot = _OH.slot_of_wire_key(str(fields.get("wire_key", "")), int(view.slots))
        if slot is None:
            return "malformed_wire_key"
        if int(composer_id) != int(slot):
            return "not_key_slot"
        # Read the map from the control store for every publication: a cached
        # view would let a host that just lost the slot keep writing for as
        # long as the cache lives.  One read per state publication.
        holder, term = view.current(force=True).holder(slot)
        return _OH.verify_writer_auth(
            auth_raw, run_id=str(run_id), slot=slot, payload=payload, holder=holder, term=term,
        )

    def _mailbox_member_pubkey(self, run_id: str, composer_id: int) -> bytes | None:
        """Key of the admitted member of the existing tier whose composer range
        contains ``composer_id`` (None when there is none or it cannot be read).

        The answer comes from the one member directory every checker uses
        (``mesh/control/member_directory.py``): a member that the validators
        revoked or that is fenced holds nothing, at most 2 s after the record."""
        dyn_ctx = getattr(getattr(self, "dyn_dispatcher", None), "context", None)
        dyn_rt = getattr(dyn_ctx, "relay_runtime", None) if dyn_ctx is not None else None
        ro = getattr(dyn_rt, "ro", None) if dyn_rt is not None else None
        store = getattr(dyn_rt, "store", None) if dyn_rt is not None else None
        if not isinstance(ro, dict) or ro.get("run_id") != run_id or store is None:
            return None
        from mesh.control.member_directory import directory_for

        directory = directory_for(
            self, "_mailbox_member_directory", store, ro,
            partition=getattr(dyn_rt, "members_partition", None),
            hwm_path=getattr(dyn_rt, "open_admission_hwm_path", None),
            head_log_head_provider=getattr(dyn_rt, "signed_head_open_admit_log_head", None),
        )
        return directory.lookup(int(composer_id)) if directory is not None else None

    def _poll_caller_check(self, request, context) -> str:
        """Refuse a Poll whose caller has not proven it owns the mailbox.

        Runs when the sealed expert profile selects it (``MESH_EVL_POLL_AUTH``,
        REQUIRED in production) AND on every run that is open to the public,
        whether or not the profile carries the key: there anyone can connect,
        and without the check anyone reads and acknowledges any composer's
        mail.  The client signs its Polls on the same condition
        (``client.py``, ``_mailbox_poll_metadata``); a caller of a public run
        with no key the relay can verify is refused.  A run that is not public
        and does not seal the key is as before.  Shared topic slots and log
        sentinels are not a composer's mailbox and keep their existing
        behaviour.  Returns the verified caller's key (hex) when the check ran
        and passed, '' when it did not run (the caller is then a caller with
        no key, whatever it says).
        """
        if not (bool(getattr(self._sealed_expert_lane_policy(), "poll_auth", False)) or self._public_run_sealed()):
            return ""
        cid = int(request.composer_id)
        if _POLL_SHARED_SLOT_MIN <= cid < _POLL_SHARED_SLOT_MAX:
            return ""
        signer = b""
        from mesh.runtime.backbone import mailbox_auth as _MA

        auth = None
        try:
            for k, v in context.invocation_metadata() or ():
                if str(k).lower() == _MA.POLL_AUTH_METADATA_KEY and v:
                    auth = bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("latin-1")
                    break
        except Exception:  # noqa: BLE001
            auth = None
        reason = ""
        try:
            parsed = _MA.verify_mailbox_poll_auth(
                auth,
                run_id=str(request.run_id),
                composer_id=cid,
                cursor=int(request.cursor),
                ack_through=int(request.ack_through),
            )
            signer = bytes(parsed["node_pubkey"])
            slot_key = None
            slot_fn = getattr(self, "_owner_host_slot_pubkey", None)
            if callable(slot_fn):
                slot_key = slot_fn(str(request.run_id), cid)
            if slot_key is not None:
                # An owner slot belongs to the host the signed map names, and
                # to nobody else.
                if bytes(slot_key) != signer:
                    raise _MA.MailboxAuthError("not_mailbox_owner", "owner slot is held by another key")
            elif parsed["learner_proof"]:
                guard = self._evidence_guard()
                if guard is None:
                    raise _MA.MailboxAuthError("not_mailbox_owner", "no learner verifier on this relay")
                try:
                    verified = guard.verify_evidence(
                        participant_id=str(parsed["participant_id"]),
                        incarnation=int(parsed["incarnation"]),
                        learner_proof=parsed["learner_proof"],
                    )
                except Exception as exc:  # noqa: BLE001
                    raise _MA.MailboxAuthError("invalid_session", str(exc)[:160]) from None
                v_pub = (
                    verified.get("node_pubkey")
                    if isinstance(verified, dict)
                    else getattr(verified, "node_pubkey", None)
                )
                if not isinstance(v_pub, (bytes, bytearray)) or bytes(v_pub) != signer:
                    raise _MA.MailboxAuthError("not_mailbox_owner", "session belongs to another key")
                if not guard.signer_may_name(verified, cid):
                    raise _MA.MailboxAuthError("not_mailbox_owner", "mailbox is not this learner's")
            else:
                member_key = self._mailbox_member_pubkey(str(request.run_id), cid)
                if member_key is None or bytes(member_key) != signer:
                    raise _MA.MailboxAuthError("not_mailbox_owner", "no admitted member with this key holds the mailbox")
            # The replay window remembers a statement only once its signer is known to hold the
            # mailbox: a statement is valid under ANY key its maker generates, and remembering
            # those would let callers nobody admitted push the owners' statements out of the
            # bounded window and present a captured one again.
            window = getattr(self, "_poll_replay_window", None)
            if window is None:
                window = self._poll_replay_window = _MA.PollReplayWindow()
            if not window.first_use(parsed["sig"]):
                raise _MA.MailboxAuthError("replayed_auth")
        except _MA.MailboxAuthError as exc:
            reason = exc.reason
            detail = str(exc)
        if reason:
            self._record("poll_refused_auth")
            self._record(f"poll_refused_{reason}")
            context.abort(grpc.StatusCode.PERMISSION_DENIED, f"poll_refused:{detail}")
        return bytes(signer).hex()

    @_gen_gated
    def Poll(self, request, context):
        self._require_signed_publication(context)
        _caller = self._poll_caller_check(request, context)
        state = self._run(request.run_id)
        self._touch_member(state, request.composer_id)
        _cid = int(request.composer_id)
        _shared = _POLL_SHARED_SLOT_MIN <= _cid < _POLL_SHARED_SLOT_MAX
        # A long poll is bounded, and it ends when its client is gone: a wait
        # that outlives its caller pins a worker thread for nothing.  A wait on
        # a shared slot (no key is asked there) is short.
        _wait_ms = max(0, min(
            int(request.wait_ms),
            int(self._POLL_SHARED_MAX_WAIT_MS if _shared else self._POLL_MAX_WAIT_MS),
        ))
        deadline = time.monotonic() + (_wait_ms / 1000.0)
        _is_active = getattr(context, "is_active", None)

        def _client_gone() -> bool:
            try:
                return callable(_is_active) and not _is_active()
            except Exception:  # noqa: BLE001
                return False

        # Waiting polls may hold at most a share of the relay's workers; a poll
        # beyond its budget is answered at once with what is queued (the client
        # polls again).  Budgets are separate for shared slots and for composer
        # mailboxes, and limited per caller BEFORE a place is taken: see
        # _poll_wait_enter.
        _wait_token = (
            self._poll_wait_enter(
                shared=_shared, address=self._peer_address_key(context), identity=_caller, mailbox=_cid,
            )
            if _wait_ms > 0 else None
        )
        _may_wait = _wait_token is not None
        try:
            if _shared:
                # A shared slot (a pub/sub topic or a log sentinel) is read by every
                # subscriber and is exempt from the caller check, so nothing a
                # caller says about it changes the relay: no mailbox object is
                # created for an id that has no queued message, and an
                # acknowledgement is ignored (subscribers never acknowledge:
                # retention of a topic is the store's, not a reader's).
                if request.ack_through:
                    self._record("poll_shared_slot_ack_ignored")
                while True:
                    with state.lock:
                        box = state.mailboxes.get(_cid)
                    if box is not None:
                        break
                    if not _may_wait or time.monotonic() >= deadline or _client_gone():
                        return
                    time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
            else:
                box = state.mailbox(_cid)
            yield from self._poll_serve(
                request, box, deadline=deadline, may_wait=_may_wait, client_gone=_client_gone,
                ack=(not _shared),
            )
        finally:
            if _wait_token is not None:
                self._poll_wait_exit(_wait_token)

    # Upper bound of one long poll.  Honest clients wait a fraction of a second
    # to a few seconds per call.
    _POLL_MAX_WAIT_MS = 30_000
    # Upper bound of one wait on a shared slot, where no key is asked.
    _POLL_SHARED_MAX_WAIT_MS = 2_000
    # Share of the worker pool that may sit in a Poll wait at one time.
    _POLL_WAIT_SHARE = 0.75
    _poll_waiters = 0

    def _poll_wait_budgets(self) -> dict:
        """How many Polls may wait at once, by class (empty when the relay has
        no configured worker count: then nothing is limited, as before).

        ``shared``: waits on shared topic slots and log sentinels, which need no
        key: a small budget of their own (a sixteenth of the workers, at least
        2, at most a quarter of all waiting places), ``shared_per_address`` of
        them per caller address.
        ``composer``: waits on composer mailboxes: everything else, which no
        shared-slot wait can take.  Where the sealed profile turns the Poll
        caller check on these callers are authenticated and one identity holds
        at most ``per_identity`` (a quarter, at least 2).  Where it is off they
        are callers with no key and one address holds at most ``per_address``
        (an eighth, at least 2).
        """
        workers = int(getattr(getattr(self, "config", None), "workers", 0) or 0)
        if workers <= 0:
            return {}
        total = max(1, int(workers * float(self._POLL_WAIT_SHARE)))
        shared = max(1, min(max(2, workers // 16), max(1, total // 4)))
        composer = max(1, total - shared)
        return {
            "shared": shared,
            "composer": composer,
            "per_address": max(2, composer // 8),
            "per_identity": max(2, composer // 4),
            "shared_per_address": min(2, shared),
        }

    def _collective_wait_budget(self) -> tuple[int, int]:
        """(places, places per caller address) for the waits of FetchResult and
        Barrier on a relay that serves learners: an eighth of the workers (at
        least 2), beside the three quarters Poll may hold, so an eighth of the
        workers is never in any wait; a quarter of those places per address (at
        least 2).  (0, 0): no configured worker count, nothing is limited."""
        workers = int(getattr(getattr(self, "config", None), "workers", 0) or 0)
        if workers <= 0:
            return 0, 0
        places = max(2, workers // 8)
        return places, max(2, places // 4)

    def _poll_wait_enter(self, *, shared: bool = False, address: str = "", identity: str = "", mailbox: int = 0,
                         cls: str = ""):
        """Take a waiting place, or None (the Poll is answered at once).

        Every limit is checked before a place is taken, under one lock; the
        token returned gives the place back in ``_poll_wait_exit``.  The tables
        hold one entry per caller that is waiting now, so they are bounded by
        the budgets."""
        lock = self.__dict__.get("_poll_wait_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_poll_wait_lock", threading.Lock())
        budgets = self._poll_wait_budgets()
        if cls == "collective":
            _places, _per_addr = self._collective_wait_budget()
            budgets = {"collective": _places, "collective_per_address": _per_addr} if _places else {}
            shared = False
        else:
            cls = "shared" if shared else "composer"
        if cls == "collective":
            who, who_limit, why = ("addr", str(address)), budgets.get("collective_per_address", 0), "address"
        elif shared:
            who, who_limit, why = ("addr", str(address)), budgets.get("shared_per_address", 0), "address"
        elif identity:
            who, who_limit, why = ("id", str(identity)), budgets.get("per_identity", 0), "identity"
        else:
            who, who_limit, why = ("addr", str(address)), budgets.get("per_address", 0), "address"
        who = (cls,) + who
        with lock:
            classes = self.__dict__.setdefault("_poll_wait_classes", {})
            callers = self.__dict__.setdefault("_poll_wait_callers", {})
            if budgets:
                if classes.get(cls, 0) >= budgets[cls]:
                    self._record("poll_wait_refused_pool_share")
                    self._record(f"poll_wait_refused_pool_{cls}")
                    return None
                if who_limit and callers.get(who, 0) >= who_limit:
                    self._record(f"poll_wait_refused_{why}")
                    return None
            classes[cls] = classes.get(cls, 0) + 1
            callers[who] = callers.get(who, 0) + 1
            self._poll_waiters += 1
            return (cls, who)

    def _poll_wait_exit(self, token) -> None:
        cls, who = token
        with self.__dict__["_poll_wait_lock"]:
            classes = self.__dict__["_poll_wait_classes"]
            callers = self.__dict__["_poll_wait_callers"]
            classes[cls] = max(0, classes.get(cls, 0) - 1)
            left = callers.get(who, 0) - 1
            if left > 0:
                callers[who] = left
            else:
                callers.pop(who, None)
            self._poll_waiters = max(0, self._poll_waiters - 1)

    def _poll_serve(self, request, box, *, deadline: float, may_wait: bool, client_gone, ack: bool):
        max_items = request.max_items or 32
        # One request carries one cumulative ACK. Replaying its DELETE/commit
        # on each 250ms long-poll wake amplified SQLite traffic and held the
        # mailbox condition while waiting for the shared index/GC locks.
        # Persist first, outside the arrival lock; a failure leaves RAM intact
        # and is retryable. Duplicate concurrent ACKs remain idempotent.
        if request.ack_through and ack:
            if self.store is not None:
                self.store.ack_mail(
                    run_id=request.run_id,
                    composer_id=int(request.composer_id),
                    through=int(request.ack_through),
                )
            with box.arrival:
                for seq in [s for s in box.items if s <= request.ack_through]:
                    acked = box.items.pop(seq, None)
                    if acked is not None:
                        box.nbytes -= len(acked.payload)
        while True:
            with box.arrival:
                # Sequences are assigned under this lock in increasing order and
                # rows are inserted in that order (recovery loads ORDER BY
                # sequence), so the dict already iterates oldest-first: no sort
                # of the whole mailbox per poll (start022: the topic mailbox
                # sort under this lock was the relay_d relay convoy).
                pending = []
                for seq, item in box.items.items():
                    if seq > request.cursor:
                        pending.append(item)
                        if len(pending) >= max_items:
                            break
                # Byte cap: 32 x 3 MiB state rows is a 96 MiB Poll that
                # fabric cannot carry. Serve a page that one fetch can
                # finish; the client loops.
                max_bytes = int(
                    os.environ.get(
                        "MESH_BACKBONE_POLL_MAX_BYTES", str(64 * 1024 * 1024)
                    )
                    or 0
                )
                if max_bytes > 0 and pending:
                    cut = []
                    used = 0
                    for item in pending:
                        n = len(item.payload)
                        if cut and used + n > max_bytes:
                            break
                        cut.append(item)
                        used += n
                    pending = cut
                if not pending and may_wait and time.monotonic() < deadline:
                    if client_gone():
                        return
                    box.arrival.wait(timeout=min(0.25, max(0.0, deadline - time.monotonic())))
                    continue
            for item in pending:
                total = len(item.payload)
                head = pb.Header()
                head.CopyFrom(item.header)
                head.total_bytes = total
                first = True
                for offset in range(0, total, _CHUNK):
                    piece = item.payload[offset : offset + _CHUNK]
                    last = offset + _CHUNK >= total
                    if first:
                        yield pb.PollItem(
                            header=head,
                            payload=piece,
                            sequence=item.sequence,
                            last_chunk=last,
                        )
                        first = False
                    else:
                        yield pb.PollItem(
                            payload=piece,
                            sequence=item.sequence,
                            last_chunk=last,
                        )
                if first:
                    yield pb.PollItem(
                        header=head,
                        payload=b"",
                        sequence=item.sequence,
                        last_chunk=True,
                    )
            self._record("mailbox_delivered", float(len(pending)))
            return

    def _trim_mailbox(self, box: Mailbox, *, run_id: str = "") -> None:
        """Bound memory. Oldest-first, and loudly -- a dropped mailbox item is
        real work lost, unlike a missed collective round.

        v16: BYTE budget alongside the item cap (the v15 relay_d flood hit
        7.2 GB under the item cap alone), and ONE alarm per trim sweep --
        the per-item warning was itself a flood (thousands of log writes
        per minute stealing relay time while consumers starved)."""
        limit = self.config.mailbox_max_items
        budget = self.config.mailbox_byte_budget
        evicted = 0
        freed = 0
        oldest_age = 0.0
        dropped: list[int] = []
        while len(box.items) > limit or (
            budget > 0 and box.nbytes > budget
        ):
            # A3 keyframe priority (EXPERT_VERSION_LOG.md §2): evict the
            # OLDEST non-keyframe row first. A missed patch breaks the
            # key's chain until a keyframe repairs it, while a missed
            # keyframe IS the repair -- so `state_keyframe` rows survive
            # every eviction sweep until nothing else remains. Scan cost
            # is the number of leading keyframes, O(1) in the common case.
            seq = None
            for cand_seq, cand in box.items.items():
                # Header-less rows (recovered/legacy/test items) are never
                # keyframes: treat a missing header as an evictable kind.
                _kind = getattr(getattr(cand, "header", None), "kind", "")
                if str(_kind or "") != "state_keyframe":
                    seq = cand_seq
                    break
            if seq is None:
                seq, item = box.items.popitem(last=False)
            else:
                item = box.items.pop(seq)
            box.nbytes -= len(item.payload)
            evicted += 1
            freed += len(item.payload)
            dropped.append(seq)
            oldest_age = max(
                oldest_age, time.monotonic() - item.stored_at
            )
            self._record("mailbox_evicted")
        if evicted and self.store is not None and run_id:
            for seq in dropped:
                try:
                    self.store.delete_mail(
                        run_id=run_id,
                        composer_id=int(box.composer_id),
                        sequence=int(seq),
                    )
                except Exception:
                    logger.exception(
                        "mailbox evict could not drop durable row %s/%s",
                        run_id,
                        seq,
                    )
        if evicted:
            self._record("mailbox_bytes_evicted", float(freed))
            logger.warning(
                "mailbox for composer %d over budget (%d items / %d bytes;"
                " caps %d items / %d bytes): evicted %d items / %d bytes"
                " in one sweep (oldest age %.0fs) -- consumer is not"
                " keeping up",
                box.composer_id, len(box.items) + evicted,
                box.nbytes + freed, limit, budget, evicted, freed,
                oldest_age,
            )

    # -------------------------------------------------------------- barrier --
    # ------------------------------------------------- assignment authority --
    def _assignment_authority(self) -> str:
        """ONE durable first-wins CAS authority: the first sorted backbone.
        Deterministic on every relay (self.backbones is validated identical
        fleet-wide at startup)."""
        return self.backbones[0]

    def _mirror_assignment_state(
        self, run_id: str, active_json: str, pending_json: str
    ) -> None:
        """Monotonic mirror install on a NON-authority relay (B13a).

        Mirrors FOLLOW the authority: a newer active/pending replaces the
        local replica (Deliver-side fences fire here too), a stale answer
        never regresses a newer local mirror, and once the authority
        serves an ACTIVE with no pending, any stale local pending row is
        resolved so its fence lifts (a mirror-only relay otherwise fences
        the moved block's old holders FOREVER)."""
        if self.store is None or not (active_json or pending_json):
            return
        # epsilon r27 (2026-09-20): every GetAssignment on a non-authority
        # relay re-installed the authority's (byte-identical) answer under
        # this process-wide mutex, holding the store lock and aging the lane
        # fence each time: ~250 grpc workers convoyed here on relay_d. An
        # answer already installed is a no-op; the memo is set only by a
        # completed install (never by the failure branch, so failures retry).
        if self._assignment_mirror_is_noop(run_id, active_json, pending_json):
            return
        # Review r5: the load→compare→write sequence spans several store
        # transactions; two concurrent mirror installs interleaving can
        # clear a pending the other just wrote (TOCTOU). All mirror
        # installs in this process funnel through one mutex — these are
        # rare control-plane ops, the lock is cheap.
        lock = getattr(self, "_assignment_mirror_lock", None)
        if lock is None:
            import threading as _threading

            lock = self._assignment_mirror_lock = _threading.Lock()
        with lock:
            if self._assignment_mirror_is_noop(run_id, active_json, pending_json):
                return
            self._mirror_assignment_state_locked(
                run_id, active_json, pending_json
            )

    def _assignment_mirror_is_noop(self, run_id: str, active_json: str, pending_json: str) -> bool:
        """True when this exact authority answer was already installed AND the
        local rows are still what that install left (a local row changed by
        another path -- a withdrawal, a mirrored retry, a test writing the
        store directly -- makes the memo stale and the install runs)."""
        memo = getattr(self, "_assignment_mirror_last", None)
        hit = memo.get(run_id) if memo else None
        if hit is None or hit[0] != (active_json, pending_json):
            return False
        try:
            local = tuple(self.store.load_assignments(run_id))
        except Exception:  # noqa: BLE001 - unreadable store: install as before
            return False
        if local != hit[1]:
            return False
        self._record("assignment_mirror_noop")
        return True

    def _assignment_mirror_done(self, run_id: str, active_json: str, pending_json: str) -> None:
        memo = getattr(self, "_assignment_mirror_last", None)
        if memo is None:
            memo = self._assignment_mirror_last = {}
        try:
            local = tuple(self.store.load_assignments(run_id))
        except Exception:  # noqa: BLE001 - no memo without the local rows
            memo.pop(run_id, None)
            return
        memo[run_id] = ((active_json, pending_json), local)
        if len(memo) > 64:
            memo.pop(next(iter(memo)))

    def _mirror_assignment_state_locked(
        self, run_id, active_json, pending_json
    ):
        answer = (active_json, pending_json)   # memo key: the authority's answer as received
        try:
            import json as _json

            from mesh.runtime.owner_assignment import (
                OwnerAssignment,
                assignment_digest,
            )

            remote_rev = -1
            remote_digest = ""
            if active_json:
                parsed_active = _json.loads(active_json)
                if isinstance(parsed_active, dict) and str(parsed_active.get("schema", "")).startswith(
                    "signed_ownership_epoch:"
                ):
                    return
                rec = OwnerAssignment.from_json_dict(parsed_active)
                remote_rev = int(rec.revision)
                remote_digest = assignment_digest(rec)
            # A digest this relay BURNED (a withdrawal applied here, a retry it
            # mirrored) is never installed as PENDING again -- a delayed answer
            # captured before the withdrawal must not resurrect it -- and a local
            # pending that is burned is never "kept" by the monotonic rule below.
            burned = set()
            burned_ok = True   # Review P1 #3: a failed burned read must never be memoized
            try:
                burned = set(self.store.load_burned_assignments(run_id))
            except Exception:  # noqa: BLE001 - no burned set: the old rule applies
                burned = set()
                burned_ok = False
            if pending_json and burned:
                try:
                    if assignment_digest(OwnerAssignment.from_json_dict(_json.loads(pending_json))) in burned:
                        pending_json = ""
                except Exception:  # noqa: BLE001 - unparseable: handled below
                    pass
            local_active, _local_pending = self.store.load_assignments(
                run_id
            )
            if local_active and active_json:
                try:
                    local_rev = int(
                        OwnerAssignment.from_json_dict(
                            _json.loads(local_active)
                        ).revision
                    )
                except Exception:  # noqa: BLE001 - unparseable local row
                    local_rev = -1
                if remote_rev < local_rev:
                    if burned_ok:
                        self._assignment_mirror_done(run_id, *answer)
                    return  # monotonic: never regress a newer mirror
            # Review r4: a DELAYED authority answer {ACTIVE r1, no
            # pending} must not clear a NEWER local PENDING (r2) that a
            # later Propose already mirrored here — pending is only
            # replaced/cleared when the remote answer is at or beyond
            # it. Reordered RPC replies are routine; deletion is not.
            _, _local_pending = self.store.load_assignments(run_id)
            local_pending_rev = -1
            if _local_pending:
                try:
                    _lp = OwnerAssignment.from_json_dict(_json.loads(_local_pending))
                    local_pending_rev = int(_lp.revision)
                    if burned and assignment_digest(_lp) in burned:
                        # withdrawn here already: resolve it now, never keep it
                        self.store.withdraw_pending_assignment(run_id, assignment_digest(_lp), "", reason="mirror_burned")
                        _local_pending = ""
                        local_pending_rev = -1
                except Exception:  # noqa: BLE001
                    local_pending_rev = -1
            remote_pending_rev = -1
            if pending_json:
                try:
                    remote_pending_rev = int(
                        OwnerAssignment.from_json_dict(
                            _json.loads(pending_json)
                        ).revision
                    )
                except Exception:  # noqa: BLE001
                    remote_pending_rev = -1
            # Keep the newer LOCAL pending in both delayed-answer shapes:
            # remote carries none (clear would regress), or remote
            # carries an OLDER one (overwrite would regress P3 -> P2).
            keep_pending = (
                _local_pending
                and (
                    (not pending_json and local_pending_rev > remote_rev)
                    or (
                        pending_json
                        and local_pending_rev > remote_pending_rev
                    )
                )
            )
            self.store.mirror_assignments(
                run_id,
                active_json,
                _local_pending if keep_pending else pending_json,
                time.time(),
            )
            if keep_pending:
                self._holder_cache_invalidate(run_id)
                if burned_ok:
                    self._assignment_mirror_done(run_id, *answer)
                return  # newer pending preserved; no resolve pass
            if active_json and not pending_json and remote_digest:
                # The authority resolved its pending: flip a same-digest
                # local pending row active and supersede stale ones.
                self.store.activate_assignment(run_id, remote_digest)
                supersede = getattr(
                    self.store, "supersede_stale_pending", None
                )
                if supersede is not None:
                    supersede(run_id, remote_digest)
            self._holder_cache_invalidate(run_id)
            if self._retire_outgoing_holders(run_id) and burned_ok:
                self._assignment_mirror_done(run_id, *answer)
        except Exception:
            logger.exception("assignment mirror install failed")

    def _mirror_from_authority(self, run_id: str) -> None:
        """Best-effort mirror refresh after forwarding a write (B13a):
        the forwarding relay re-reads the authority and follows it, so no
        relay keeps serving a stale ACTIVE/PENDING it once mirrored."""
        if (
            self.store is None
            or self.backbone_self == self._assignment_authority()
        ):
            return
        try:
            st = self._peer_stub(self._assignment_authority())
            remote = st.GetAssignment(
                pb.AssignmentQuery(run_id=run_id), timeout=10.0
            )
        except Exception:
            logger.exception(
                "assignment mirror refresh unreachable for %s", run_id
            )
            return
        self._mirror_assignment_state(
            run_id, remote.active_json, remote.pending_json
        )

    @_gen_gated
    def GetAssignment(self, request, context):
        self._run(request.run_id)  # admission gate only
        dyn_payload = self._dyn_ownership_epoch_assignment_json(str(request.run_id), context=context)
        if dyn_payload is not None:
            return pb.AssignmentState(active_json=dyn_payload, pending_json="")
        active, pending = self.store.load_assignments(request.run_id)
        if self.backbone_self != self._assignment_authority():
            # AUTHORITATIVE pull-through (adoption drill flip G3/C3): a
            # mirror answers with the authority's CURRENT state, not
            # whatever it last replicated. The old empty-active-only pull
            # served a stale non-empty ACTIVE forever — Deliver fences on
            # that relay then fenced the WRONG holders after an adoption.
            # The install below is MONOTONIC (_mirror_assignment_state:
            # a lower-revision remote never regresses a newer mirror),
            # so a lagging authority answer degrades to a no-op.
            try:
                st = self._peer_stub(self._assignment_authority())
                remote = st.GetAssignment(request, timeout=10.0)
            except grpc.RpcError:
                if not active:
                    # r2 P0-1/2 tail: an empty answer here would read as
                    # "identity era" to every client and silently
                    # un-promote routing. Unreachable authority + no
                    # local state is an ERROR, never an empty success.
                    context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        "assignment_authority_unreachable",
                    )
                # Availability under partition: the local mirror serves
                # (it can only be the authority's past, never a fork —
                # all writes forward to the one CAS point).
                return pb.AssignmentState(
                    active_json=active, pending_json=pending
                )
            if remote.active_json or remote.pending_json:
                # r2 P0-2: persist the replica so Deliver-side ownership
                # fences fire on THIS relay too, not only at the
                # authority. REPLACES a stale local ACTIVE/PENDING when
                # the authority's revision is higher (monotonic install:
                # fence lift + holder-cache invalidation included).
                self._mirror_assignment_state(
                    request.run_id, remote.active_json, remote.pending_json
                )
                active, pending = self.store.load_assignments(
                    request.run_id
                )
        return pb.AssignmentState(active_json=active, pending_json=pending)

    @_gen_gated
    def ClaimLease(self, request, context):
        """Leader lease for an exact-publication channel (51f5 R3: the
        attention indexer bundle). Minted by the assignment authority only
        (mirrors forward, exactly like ProposeAssignment). Rule: a live
        owner renews its own lease; a vacant lease, an expired one, or one
        whose holder is no longer a live owner goes to the LOWEST live owner
        node id, with a fresh fencing term; everyone else learns the holder.
        Durable in the store (a relay restart must not forget the holder or
        the term) with an in-memory fallback for storeless test relays.
        For msa_indexer, publications renew progress, claims do not; after
        expiry the first different live claimant wins, so a wedged but still
        roster-live lower node cannot block healthy fallback owners."""
        from mesh.control.services import require_static_rpc
        require_static_rpc(self, context)  # A1 I-05 / AT-21, J §8.8 mount
        run_id = str(request.run_id)
        channel = str(request.channel or "msa_indexer")
        authority = self._assignment_authority()
        if len(self.backbones) > 1 and self.backbone_self != authority:
            try:
                return self._peer_stub(authority).ClaimLease(request, timeout=15.0)
            except Exception as exc:  # noqa: BLE001
                self._record("lease_forward_failures")
                logger.warning("ClaimLease forward to %s failed: %s", authority, exc)
                return pb.LeaseGrant(granted=False, reason="authority_unreachable")
        state = self._run(run_id)
        self._touch_member(state, int(request.composer_id))
        owners = self._csrda_expected_boxes(state)
        node = int(request.node_id)
        cid = int(request.composer_id)
        now = time.time()
        ttl = float(request.ttl_s) if float(request.ttl_s) > 0 else float(
            os.environ.get("MESH_BACKBONE_LEASE_TTL_S", "900") or 900.0
        )
        progress_lease = channel == "msa_indexer"
        if progress_lease:
            ttl = min(ttl, float(os.environ.get("MESH_INDEXER_BUNDLE_LEASE_TTL_S", "120")))
        if not hasattr(self, "_lease_lock"):
            self._lease_lock = threading.Lock()
            self._leases = {}
        with self._lease_lock:
            cur = (
                self.store.load_lease(run_id, channel)
                if self.store is not None
                else self._leases.get((run_id, channel))
            )

            def _persist(rec: dict) -> None:
                if self.store is not None:
                    self.store.put_lease(
                        run_id=run_id, channel=channel,
                        holder_composer=rec["holder_composer"],
                        holder_node=rec["holder_node"], term=rec["term"],
                        granted_at=rec["granted_at"], expires_at=rec["expires_at"],
                    )
                else:
                    self._leases[(run_id, channel)] = dict(rec)

            def _reply(granted: bool, reason: str, rec: dict | None) -> "pb.LeaseGrant":
                if rec is None:
                    return pb.LeaseGrant(granted=granted, reason=reason)
                return pb.LeaseGrant(
                    granted=granted, holder_composer=int(rec["holder_composer"]),
                    holder_node=int(rec["holder_node"]), term=int(rec["term"]),
                    expires_in_s=max(0.0, float(rec["expires_at"]) - now),
                    reason=reason,
                )

            # R2 lane fence: a fenced node (pending retirement/remap or
            # retired) neither claims nor renews; a fenced HOLDER is not live.
            fenced_nodes = self._lane_fenced(run_id)[1]
            owners = set(owners) - set(fenced_nodes)
            if not owners:
                self._record("lease_denied_no_owners")
                return _reply(False, "no_owners", cur)
            if node not in owners:
                self._record("lease_denied_not_owner")
                return _reply(False, "fenced" if node in fenced_nodes else "not_owner", cur)
            if cur is not None:
                holder_live = int(cur["holder_node"]) in owners
                expired = now >= float(cur["expires_at"])
                if int(cur["holder_node"]) == node and (not expired or not progress_lease):
                    # Indexer claims attest liveness, not useful progress.
                    # Only accepted publications extend its lease. Otherwise
                    # an alive trainer with a broken publisher fences every
                    # healthy fallback forever.
                    expires = min(float(cur["expires_at"]), now + ttl) if progress_lease else now + ttl
                    rec = dict(cur, holder_composer=cid, expires_at=expires)
                    _persist(rec)
                    self._record("lease_renewed")
                    return _reply(True, "renewed", rec)
                if holder_live and not expired:
                    self._record("lease_denied_held")
                    return _reply(False, "held", cur)
            expired_progress = progress_lease and cur is not None and now >= float(cur["expires_at"])
            if expired_progress and len(owners) > 1 and node == int(cur["holder_node"]):
                return _reply(False, "publication_stalled", cur)
            # At expiry the first OTHER live owner claiming wins the CAS.
            # Waiting for the lowest roster member would wedge again if its
            # lane worker, rather than its whole trainer, had also stopped.
            if not expired_progress and node != min(owners):
                self._record("lease_denied_not_lowest")
                return _reply(False, "not_lowest_live_owner", cur)
            term = (int(cur["term"]) + 1) if cur is not None else 1
            rec = {
                "holder_composer": cid, "holder_node": node, "term": term,
                "granted_at": now, "expires_at": now + ttl,
            }
            _persist(rec)
            self._record("lease_granted")
            logger.info(
                "lease %s/%s granted to node=%d composer=%d term=%d ttl=%.0fs "
                "(previous: %s)", run_id, channel, node, cid, term, ttl,
                "none" if cur is None else
                f"node={cur['holder_node']} term={cur['term']} "
                f"{'expired' if now >= cur['expires_at'] else 'dead-holder'}",
            )
            return _reply(True, "granted", rec)

    _BUNDLE_MAX_BYTES = 256 * 1024 * 1024

    def _bundle_authority(self) -> bool:
        return len(self.backbones) <= 1 or self.backbone_self == self._assignment_authority()

    def _handoff_channel(self, run_id: str, channel: str):
        """(refusal, target_epoch, block, rt, ro) of an ``ownership-handoff/<epoch>/<block>`` channel:
        the checks of a handoff bundle that need neither its writer nor its body."""
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return "dyn_ownership_unavailable", 0, 0, None, None
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if not dynamic_ownership_epochs_enabled(ro):
            return "dynamic_ownership_disabled", 0, 0, rt, ro
        parts = channel.split("/")
        if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
            return "malformed_handoff_channel", 0, 0, rt, ro
        block = int(parts[2])
        geom = ro.get("geometry") or {}
        if not (0 <= block < int(geom.get("B", 0) or 0)):
            return "invalid_block", 0, block, rt, ro
        return "", int(parts[1]), block, rt, ro

    def _publish_bundle_precheck(self, first, context) -> str:
        """'' when the body of a bundle may be read on a relay of a public run, else the refusal.

        The only bundle such a run has is a planned handoff of a block's state, written by the
        block's active writer with its signed statement.  The statement's signature is verified
        first (no read of the control store for a caller that holds no key), then the same writer
        check the bundle gets after its body (``_dyn_verify_writer_for_block``: epoch, fences,
        identity, admission), on the statement alone; the digest it names is compared with the
        body at the end, by the full check.  The indexer channel belongs to static runs and is
        refused by its own rule; any other channel has no caller authentication and no way to
        obtain its lease in such a run."""
        try:
            header = first.header if (first is not None and first.HasField("header")) else None
        except Exception:  # noqa: BLE001
            header = None
        if header is None:
            return "no_header"
        if int(first.total_bytes or 0) > self._BUNDLE_MAX_BYTES:
            return "too_large"
        run_id = str(header.run_id)
        channel = str(header.channel or "msa_indexer")
        if channel == "msa_indexer":
            from mesh.control.services import require_static_rpc
            require_static_rpc(self, context)            # aborts on a dynamic relay, as after the body
            return ""
        if not channel.startswith("ownership-handoff/"):
            self._record("unauthenticated_lane_refused")
            return "lane_closed: this channel has no caller authentication"
        why, _epoch, block, _rt, _ro = self._handoff_channel(run_id, channel)
        if why:
            return why
        auth_raw = self._extract_writer_auth_bytes(None, context)
        if not auth_raw:
            return "missing_writer_auth"
        from mesh.control.ownership_epoch import verify_writer_publish_auth
        from mesh.wire.status import DynError
        try:
            verify_writer_publish_auth(
                auth_raw, run_id=run_id, payload=None, expected_composer_id=int(header.composer_id),
                expected_channel=channel,
            )
        except DynError:
            return "invalid_writer_auth"
        err = self._dyn_verify_writer_for_block(
            run_id, block, composer_id=int(header.composer_id), claimed_term=int(header.term), payload=None,
            channel=channel, auth_raw=auth_raw,
        )
        return "dynamic_ownership_disabled" if err == "__DISABLED__" else (err or "")

    def PublishBundle(self, request_iterator, context):
        """Exact-publication bundle (51f5 R3). Accepted ONLY from the lease
        holder with the current term and a strictly newer version; a mirror
        forwards the whole payload to the assignment authority. Durable
        before the ack (the row + blob are the promise)."""
        if self._public_run_sealed():
            # WRITER FIRST on a relay of a public run: the first chunk names the channel and the
            # writer, and everything that can be decided without the body is decided before one
            # more chunk is read.  (Elsewhere, at defaults, the stream is read as before.)
            from . import relay_caller_auth as _rca

            _first, request_iterator = _rca.peek_first(request_iterator)
            _why = self._publish_bundle_precheck(_first, context)
            if _why:
                self._record("bundle_refused_before_body")
                return pb.BundleAck(accepted=False, reason=_why)
        header = None
        chunks: list[bytes] = []
        total = 0
        for chunk in request_iterator:
            if header is None and chunk.HasField("header"):
                header = chunk.header
            if chunk.payload:
                total += len(chunk.payload)
                if total > self._BUNDLE_MAX_BYTES:
                    self._record("bundle_refused_too_large")
                    return pb.BundleAck(accepted=False, reason="too_large")
                chunks.append(bytes(chunk.payload))
            if chunk.last_chunk:
                break
        if header is None:
            return pb.BundleAck(accepted=False, reason="no_header")
        payload = b"".join(chunks)
        run_id = str(header.run_id)
        channel = str(header.channel or "msa_indexer")
        if channel == "msa_indexer":
            from mesh.control.services import require_static_rpc
            require_static_rpc(self, context)  # A1 I-05 / AT-21, J §8.8 mount
        if not self._bundle_authority():
            try:
                authority = self._assignment_authority()
                stub = self._peer_stub(authority)

                def _replay():
                    first = True
                    for offset in range(0, max(len(payload), 1), _CHUNK):
                        piece = payload[offset:offset + _CHUNK]
                        msg = pb.BundleChunk(
                            payload=piece, last_chunk=offset + _CHUNK >= len(payload),
                            total_bytes=len(payload),
                        )
                        if first:
                            msg.header.CopyFrom(header)
                            first = False
                        yield msg

                fwd_auth = self._extract_writer_auth_bytes(None, context)
                fwd_meta = None
                if fwd_auth:
                    from mesh.control.ownership_epoch import WRITER_AUTH_METADATA_KEY

                    fwd_meta = [(WRITER_AUTH_METADATA_KEY, fwd_auth)]
                return stub.PublishBundle(_replay(), timeout=120.0, metadata=fwd_meta)
            except Exception as exc:  # noqa: BLE001
                self._record("bundle_forward_failures")
                logger.warning("PublishBundle forward failed: %s", exc)
                return pb.BundleAck(accepted=False, reason="authority_unreachable")
        state = self._run(run_id)
        self._touch_member(state, int(header.composer_id))
        digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
        if str(header.checksum) != digest:
            self._record("bundle_refused_checksum")
            return pb.BundleAck(accepted=False, reason="checksum_mismatch")
        if channel.startswith("ownership-handoff/"):
            return self._handle_ownership_handoff_bundle(run_id, channel, header, payload, digest, context=context)
        if not hasattr(self, "_lease_lock"):
            self._lease_lock = threading.Lock()
            self._leases = {}
        with self._lease_lock:
            lease = (
                self.store.load_lease(run_id, channel)
                if self.store is not None
                else self._leases.get((run_id, channel))
            )
            if lease is None:
                self._record("bundle_refused_no_lease")
                return pb.BundleAck(accepted=False, reason="no_lease")
            # R2 lane fence: a fenced node's exact publications are refused
            # even while it still holds the lease term.
            _fence = self._lane_fence_node(run_id, int(header.node_id))
            if _fence:
                self._record("bundle_refused_fenced")
                return pb.BundleAck(accepted=False, reason=("lane_fence_unavailable" if _fence == "lane_fence_unavailable" else "fenced"), term=int(lease["term"]))
            if int(lease["holder_node"]) != int(header.node_id):
                self._record("bundle_refused_not_holder")
                return pb.BundleAck(
                    accepted=False, reason="not_holder", term=int(lease["term"])
                )
            if int(lease["term"]) != int(header.term):
                self._record("bundle_refused_stale_term")
                return pb.BundleAck(
                    accepted=False, reason="stale_term", term=int(lease["term"])
                )
            if channel == "msa_indexer" and time.time() >= float(lease["expires_at"]):
                self._record("bundle_refused_lease_expired")
                return pb.BundleAck(accepted=False, reason="lease_expired", term=int(lease["term"]))
            if not hasattr(self, "_bundles"):
                self._bundles = {}
            cur = (
                self.store.load_bundle(run_id, channel)
                if self.store is not None
                else self._bundles.get((run_id, channel))
            )
            if cur is not None and int(header.version) <= int(cur["version"]):
                self._record("bundle_refused_version_regression")
                return pb.BundleAck(
                    accepted=False, reason="version_regression",
                    version=int(cur["version"]), term=int(cur["term"]),
                )
            now = time.time()
            if self.store is not None:
                cid = self.store.put_bundle(
                    run_id=run_id, channel=channel, version=int(header.version),
                    term=int(header.term), payload=payload, checksum=digest,
                    published_at=now,
                )
            else:
                cid = "mem:" + digest
                self._bundles[(run_id, channel)] = {
                    "version": int(header.version), "term": int(header.term),
                    "cid": cid, "checksum": digest, "nbytes": len(payload),
                    "published_at": now, "payload": payload,
                }
            if channel == "msa_indexer":
                renewed = dict(lease, granted_at=now, expires_at=now + float(
                    os.environ.get("MESH_INDEXER_BUNDLE_LEASE_TTL_S", "120")))
                if self.store is not None:
                    self.store.put_lease(run_id=run_id, channel=channel,
                                         holder_composer=renewed["holder_composer"],
                                         holder_node=renewed["holder_node"], term=renewed["term"],
                                         granted_at=renewed["granted_at"], expires_at=renewed["expires_at"])
                else:
                    self._leases[(run_id, channel)] = renewed
        self._record("bundle_published")
        self._record("bundle_published_bytes", float(len(payload)))
        self._note_progress(run_id, int(header.node_id), "bundle")
        logger.info(
            "bundle %s/%s v%d term=%d published by node=%d (%d bytes)",
            run_id, channel, int(header.version), int(header.term),
            int(header.node_id), len(payload),
        )
        return pb.BundleAck(
            accepted=True, reason="accepted", version=int(header.version),
            term=int(header.term), cid=str(cid),
        )

    def _bundle_current(self, run_id: str, channel: str):
        """(row, payload) for the newest local bundle, or (None, None)."""
        if self.store is not None:
            row = self.store.load_bundle(run_id, channel)
            if row is None:
                return None, None
            try:
                return row, self.store.blobs.get(row["cid"])
            except FileNotFoundError:
                self._record("bundle_blob_missing")
                return None, None
        row = getattr(self, "_bundles", {}).get((run_id, channel))
        return (row, row["payload"]) if row is not None else (None, None)

    def FetchBundle(self, request, context):
        """Newest bundle above the caller's have_version, chunked; the first
        chunk carries the header. A header-only chunk (version == the caller's
        have_version, total_bytes 0) means "nothing newer". Mirrors pull
        through from the authority and cache, so the authority serves relays,
        not the fleet."""
        run_id = str(request.run_id)
        channel = str(request.channel or "msa_indexer")
        have = int(request.have_version)
        self._run(run_id)
        row, payload = self._bundle_current(run_id, channel)
        if not self._bundle_authority():
            local_version = int(row["version"]) if row is not None else -1
            try:
                stub = self._peer_stub(self._assignment_authority())
                header = None
                pulled: list[bytes] = []
                for chunk in stub.FetchBundle(
                    pb.BundleRequest(run_id=run_id, channel=channel,
                                     have_version=local_version,
                                     composer_id=int(request.composer_id)),
                    timeout=120.0,
                ):
                    if header is None and chunk.HasField("header"):
                        header = chunk.header
                    if chunk.payload:
                        pulled.append(bytes(chunk.payload))
                if header is not None and int(header.version) > local_version and pulled:
                    payload = b"".join(pulled)
                    digest = hashlib.blake2b(payload, digest_size=16).hexdigest()
                    if digest == str(header.checksum):
                        if self.store is not None:
                            self.store.put_bundle(
                                run_id=run_id, channel=channel,
                                version=int(header.version), term=int(header.term),
                                payload=payload, checksum=digest,
                                published_at=time.time(),
                            )
                        else:
                            if not hasattr(self, "_bundles"):
                                self._bundles = {}
                            self._bundles[(run_id, channel)] = {
                                "version": int(header.version), "term": int(header.term),
                                "cid": "mem:" + digest, "checksum": digest,
                                "nbytes": len(payload), "published_at": time.time(),
                                "payload": payload,
                            }
                        self._record("bundle_mirror_pulls")
                        row, payload = self._bundle_current(run_id, channel)
            except Exception as exc:  # noqa: BLE001
                self._record("bundle_mirror_pull_failures")
                logger.warning("FetchBundle pull-through failed: %s", exc)
        if row is None or int(row["version"]) <= have:
            self._record("bundle_fetch_not_newer")
            yield pb.BundleChunk(
                last_chunk=True, total_bytes=0,
                header=pb.BundleHeader(
                    run_id=run_id, channel=channel,
                    version=int(row["version"]) if row is not None else -1,
                    term=int(row["term"]) if row is not None else 0,
                    checksum=str(row["checksum"]) if row is not None else "",
                ),
            )
            return
        self._record("bundle_fetches")
        self._record("bundle_fetch_bytes", float(len(payload)))
        total = len(payload)
        first = True
        for offset in range(0, max(total, 1), _CHUNK):
            piece = payload[offset:offset + _CHUNK]
            msg = pb.BundleChunk(
                payload=piece, last_chunk=offset + _CHUNK >= total, total_bytes=total,
            )
            if first:
                msg.header.CopyFrom(pb.BundleHeader(
                    run_id=run_id, channel=channel, version=int(row["version"]),
                    term=int(row["term"]), checksum=str(row["checksum"]),
                ))
                first = False
            yield msg

    def ProposeAssignment(self, request, context):
        from mesh.control.services import require_static_rpc
        require_static_rpc(self, context)  # A1 I-05 / AT-21, J §8.8 mount
        self._run(request.run_id)
        withdrawal = self._parse_assignment_withdrawal(request.candidate_json)
        if withdrawal is not None:
            return self._withdraw_pending_assignment(request, withdrawal, context)
        resolution = self._parse_assignment_resolve(request.candidate_json)
        if resolution is not None:
            return self._resolve_assignment(request, resolution, context)
        from mesh.runtime.owner_assignment import (
            AssignmentError,
            OwnerAssignment,
            assignment_digest,
            validate_assignment,
        )

        # B14: roster-position composer tiling (node 18 -> composers
        # 152-159 on prod80_plus2) only block-aligns under the roster's
        # node->composer map; the relay reads it from the env so it can
        # validate such candidates. A malformed map is a loud refusal,
        # never a silent identity fallback.
        try:
            from mesh.runtime.active_assignment import (
                node_composer_layout_from_env,
            )

            _node_layout = node_composer_layout_from_env()
        except Exception as exc:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"node_composer_map_invalid:{exc}",
            )
        # Verify the candidate parses, is structurally valid, and its
        # digest is self-consistent — the authority never persists an
        # unverifiable record.
        try:
            import json as _json

            cand = OwnerAssignment.from_json_dict(
                _json.loads(request.candidate_json)
            )
            digest = assignment_digest(cand)
            validate_assignment(cand, node_layout=_node_layout)
        except Exception as exc:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"assignment_invalid:{exc}",
            )
        if str(cand.prev_digest) != str(request.prev_digest):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "assignment_prev_digest_mismatch",
            )
        if str(cand.run_id) != str(request.run_id):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"assignment_run_mismatch:{cand.run_id}",
            )
        if self.backbone_self != self._assignment_authority():
            # Forward: exactly one durable decision point (round-2 B5+). The
            # authority's refusal reaches the client with ITS status code and
            # detail (2026-09-23 review P2: a FAILED_PRECONDITION re-wrapped as
            # UNKNOWN by the forwarding relay read as an ambiguous outcome).
            st = self._peer_stub(self._assignment_authority())
            decision = self._forward_to_authority(
                context, lambda: st.ProposeAssignment(request, timeout=15.0)
            )
            # B13a: the forwarding relay FOLLOWS the authority it just
            # wrote through — its mirror picks up the standing PENDING
            # (fence spread) instead of serving pre-proposal state.
            self._mirror_from_authority(request.run_id)
            return decision
        # A BURNED digest never stands again (r2 P0-4 superseded rows used to
        # keep the parent edge; a WITHDRAWN row is deleted, so the replay of
        # its record by an old client must be refused by name), and a block
        # whose burned attempt was WITHDRAWN with a term floor is only adopted
        # at or above that floor (the writer-term check holds against old
        # clients too, not only against the coordinator's own term choice).
        if digest in self.store.load_burned_assignments(request.run_id):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"assignment_burned_replay:{digest}",
            )
        # {block: new term} for every block the candidate ADOPTS (a holder change /
        # un-retire vs its parent): the withdrawal floors bind exactly those, both here
        # (a named refusal) and inside the store's CAS transaction (the race guard)
        _adoption_terms = {}
        _rec_json = self.store.load_assignment_json_by_digest(
            request.run_id, str(cand.prev_digest)
        )
        _parent_of = None
        if _rec_json:
            try:
                _parent_of = OwnerAssignment.from_json_dict(_json.loads(_rec_json))
            except Exception:  # noqa: BLE001
                _parent_of = None
        if _parent_of is None:
            from mesh.runtime.owner_assignment import identity_assignment as _ident_of

            _ident = _ident_of(
                run_id=str(cand.run_id), generation=str(cand.generation),
                owner_modulus=int(cand.owner_modulus), node_span=int(cand.node_span),
            )
            if assignment_digest(_ident) == str(cand.prev_digest):
                _parent_of = _ident
        for _blk in range(int(cand.owner_node_count())):
            if int(_blk) in cand.retired_slot_set:
                continue
            if _parent_of is None or cand.node_of(int(_blk)) != _parent_of.node_of(int(_blk)) or (
                int(_blk) in _parent_of.retired_slot_set
            ):
                _adoption_terms[int(_blk)] = max(int(cand.term_of(_s)) for _s in cand.block_slots(int(_blk)))
        _floors = self.store.load_withdrawal_floors(request.run_id)
        for _blk, _term in sorted(_adoption_terms.items()):
            _floor = int(_floors.get(int(_blk), 0) or 0)
            if _term < _floor:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"assignment_term_below_withdrawal_floor:block={_blk} term={_term} floor={_floor}",
                )
        # Full transition validation against the durable head this
        # candidate claims to succeed (P0-2: a record that merely hashes
        # right must not stand PENDING). A candidate may chain onto the
        # current ACTIVE head or, for a higher-term retry, onto the
        # standing pending it supersedes.
        active_json, pending_json = self.store.load_assignments(
            request.run_id
        )
        head = None
        head_json = None
        _parent_rec = None
        # the standing PENDING this candidate supersedes (a higher-term retry
        # chained onto it); '' for a proposal chained onto the ACTIVE head
        _supersedes_pending = ""
        for head_json_c in (pending_json, active_json):
            if not head_json_c:
                continue
            try:
                rec = OwnerAssignment.from_json_dict(
                    _json.loads(head_json_c)
                )
            except Exception:
                continue
            if str(cand.prev_digest) == assignment_digest(rec):
                head = rec
                head_json = head_json_c
                break
        if head is not None:
            _parent_rec = head
            try:
                validate_assignment(
                    cand, prev=head, node_layout=_node_layout
                )
            except AssignmentError as exc:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"assignment_transition:{exc}",
                )
            if pending_json and str(cand.prev_digest) == assignment_digest(
                head
            ) and head_json is pending_json:
                _supersedes_pending = str(cand.prev_digest)
                # r2 P0-4: chaining onto a PENDING is ONLY the higher-term
                # retry of that failed attempt. It must remap exactly the
                # block the pending moved vs ITS OWN parent — otherwise a
                # different-block proposal would supersede the pending and
                # smuggle its never-installed remap into activation.
                parent_json = self.store.load_assignment_json_by_digest(
                    request.run_id, str(head.prev_digest)
                )
                parent = None
                if parent_json:
                    try:
                        parent = OwnerAssignment.from_json_dict(
                            _json.loads(parent_json)
                        )
                    except Exception:
                        parent = None
                if parent is None:
                    from mesh.runtime.owner_assignment import (
                        identity_assignment,
                    )

                    ident = identity_assignment(
                        run_id=str(head.run_id),
                        generation=str(head.generation),
                        owner_modulus=int(head.owner_modulus),
                        node_span=int(head.node_span),
                    )
                    if assignment_digest(ident) == str(head.prev_digest):
                        parent = ident
                if parent is not None:
                    _blocks = len(head.checkpoint_slot_to_node)
                    _pending_moved = [
                        blk for blk in range(_blocks)
                        if head.node_of(blk) != parent.node_of(blk)
                    ]
                    _cand_moved = [
                        blk for blk in range(_blocks)
                        if cand.node_of(blk) != head.node_of(blk)
                    ]
                    if _pending_moved != _cand_moved:
                        context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            f"assignment_retry_block_mismatch:"
                            f"pending={_pending_moved} cand={_cand_moved}",
                        )
        else:
            # r2 P0-3: an implicit-genesis proposal (no durable head its
            # prev names) must be revision 1 chained onto the IDENTITY
            # record for its own declared shape, validated as a full
            # transition. A record fabricated at a foreign shape also
            # fails every trainer's install-time modulus check.
            from mesh.runtime.owner_assignment import identity_assignment

            if int(cand.revision) != 1:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"assignment_genesis_revision:{cand.revision}",
                )
            ident = identity_assignment(
                run_id=str(cand.run_id),
                generation=str(cand.generation),
                owner_modulus=int(cand.owner_modulus),
                node_span=int(cand.node_span),
            )
            if str(cand.prev_digest) != assignment_digest(ident):
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "assignment_genesis_prev_mismatch",
                )
            _parent_rec = ident
            try:
                validate_assignment(
                    cand, prev=ident, node_layout=_node_layout
                )
            except AssignmentError as exc:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"assignment_transition:{exc}",
                )
        # ---- B12: adoption evidence (ceremony step 3) --------------------
        # A transition that gives a block a HOLDER (holder-node change or
        # un-retire) is an ADOPTION and must be backed by a durable
        # adoption-evidence head proving the candidate's bank holds the
        # attested version/checksum high-water and that the version/scale
        # floors ratify AT or ABOVE it — floors below the high-water
        # relabel stale state as newer.  A pure RETIRE moves no state and
        # needs no evidence (its advanced terms fence the dead owner).
        _floor_update: dict = {}
        _evidence_binding = None
        if _parent_rec is not None and os.environ.get(
            "MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "1"
        ) == "1":
            _blocks_n = len(cand.checkpoint_slot_to_node)
            _adopt_blocks = [
                b
                for b in range(_blocks_n)
                if cand.node_of(b) != _parent_rec.node_of(b)
                or (
                    b in _parent_rec.retired_slot_set
                    and b not in cand.retired_slot_set
                )
            ]
            if _adopt_blocks:
                from mesh.runtime.promotion import (
                    adoption_evidence_key,
                    verify_adoption_evidence,
                )

                _ev_key = adoption_evidence_key(int(_adopt_blocks[0]))
                _ev_rows = self.store.load_promotion_heads(
                    request.run_id, [_ev_key]
                )
                if not _ev_rows:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        f"adoption_evidence_missing:{_ev_key} (put the "
                        "attested high-water evidence head before the "
                        "CAS, or set MESH_ASSIGNMENT_ADOPTION_EVIDENCE=0 "
                        "for a drill)",
                    )
                def _head_digest(record_json):
                    try:
                        return str(_json.loads(record_json).get("assignment_digest", ""))
                    except Exception:  # noqa: BLE001 - an unreadable head names nothing
                        return ""

                if _supersedes_pending:
                    # the superseded PENDING's accepted source must be on record before its
                    # provisional heads are excluded: its digest-bound evidence, a floor row
                    # it produced, or its own heads (round 3 P0-4). A pre-upgrade PENDING
                    # whose evidence was overwritten before the authority upgrade FAILS
                    # CLOSED here (withdraw it -- the withdrawal needs no evidence -- and
                    # adopt afresh from the ACTIVE record).
                    self._bind_standing_pending_evidence(request.run_id)
                    _p16 = _supersedes_pending[:16]
                    _sources = getattr(self.store, "content_floor_sources", lambda _r: set())(request.run_id)
                    _has_source = any(str(src).endswith(":" + _p16) for src in _sources) or bool(
                        self.store.load_promotion_heads(
                            request.run_id,
                            [adoption_evidence_key(int(_adopt_blocks[0])) + f":digest={_supersedes_pending}"],
                        )
                    ) or any(
                        _head_digest(_rj) == _supersedes_pending
                        for _k, _rj in self.store.load_promotion_heads(request.run_id)
                        if not str(_k).startswith("adoption_evidence:")
                    )
                    if not _has_source:
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"retry_source_floor_unknown:{_supersedes_pending[:16]} (the superseded PENDING's "
                            "accepted evidence is not on record; withdraw it and adopt from the ACTIVE record)",
                        )
                if str(digest) and self.store.load_assignment_json_by_digest(request.run_id, digest):
                    # an idempotent re-proposal never rebinds this digest's evidence to other
                    # candidate tuples (round 3 P0-3)
                    _bound = self.store.load_promotion_heads(
                        request.run_id, [adoption_evidence_key(int(_adopt_blocks[0])) + f":digest={digest}"]
                    )
                    if _bound and self.store.evidence_candidate_tuples(_bound[0][1]) != \
                            self.store.evidence_candidate_tuples(_ev_rows[0][1]):
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"adoption_evidence_rebind_refused:{digest[:16]} (this digest was accepted with other "
                            "candidate tuples; a different bank is a new attempt)",
                        )
                try:
                    _ev = _json.loads(_ev_rows[0][1])
                    # A higher-term retry chained onto the standing PENDING: that
                    # PENDING never activated and THIS proposal's CAS burns it
                    # (atomically, require_pending_parent below). Its per-key heads
                    # RELABEL their source content one base higher under a term
                    # nobody ever wrote under; consulting them before the burn made
                    # every retry candidate "stale" -- the 2026-09-23 slot-13
                    # livelock (n16's (3,1) heads vs every adopter's (2,1)). Only
                    # that PENDING's heads are excluded, and the COMMITTED CONTENT
                    # FLOOR (the verified source tuples of every accepted adoption
                    # and of every burned provisional head, plus the excluded heads'
                    # own source tuples) is consulted instead: excluding a relabel
                    # never lowers the high-water.
                    _durable = self._durable_promotion_heads(
                        request.run_id,
                        exclude_digests=(_supersedes_pending,) if _supersedes_pending else (),
                    )
                    _floor = self._content_floor(
                        request.run_id,
                        provisional_of=_supersedes_pending,
                    )
                    verify_adoption_evidence(
                        _ev,
                        prior=_parent_rec,
                        candidate=cand,
                        durable_heads=_durable,
                        content_floor=_floor,
                    )
                    _floor_update = {
                        str(k): tuple(v.get("candidate") or ())
                        for k, v in dict(_ev.get("keys") or {}).items()
                        if isinstance(v, dict)
                    }
                    _bound_ev = dict(_ev, assignment_digest=digest)
                    _evidence_binding = (
                        adoption_evidence_key(int(_adopt_blocks[0])) + f":digest={digest}",
                        _json.dumps(_bound_ev, sort_keys=True),
                    )
                except AssignmentError as exc:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        f"adoption_evidence_invalid:{exc}",
                    )
                except Exception as exc:  # noqa: BLE001
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        f"adoption_evidence_unreadable:{exc!r}",
                    )
        from mesh.runtime.backbone.store import EvidenceRebindRefused, EvidenceStale

        try:
            won, standing = self.store.propose_assignment(
                request.run_id, digest, str(request.prev_digest),
                int(cand.revision), request.candidate_json, time.time(),
                adoption_terms=_adoption_terms,
                require_pending_parent=bool(_supersedes_pending),
                content_floor=_floor_update or None,
                evidence_binding=_evidence_binding,
                exclude_head_digest=_supersedes_pending,
            )
        except EvidenceRebindRefused as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except EvidenceStale as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"adoption_evidence_invalid:{exc}")
        return pb.AssignmentDecision(won=won, standing_json=standing)

    # -- B5 authoritative resolution of an ambiguous attempt (2026-09-23) --------
    ASSIGNMENT_RESOLVE_SCHEMA = "assignment_resolve:1"
    ASSIGNMENT_STATUS_SCHEMA = "assignment_status:1"
    ADOPTER_FENCE_SCHEMA = "adopter_fence:1"

    @staticmethod
    def _parse_assignment_resolve(candidate_json):
        """The ``assignment_resolve:1`` document carried in
        ``AssignmentPropose.candidate_json`` (the proto is frozen, like the
        withdrawal), or None for anything else. An old relay parses it as an
        invalid record (INVALID_ARGUMENT ``assignment_invalid``) and changes
        nothing: callers treat that as UNRESOLVED, never as an answer."""
        import json as _json

        try:
            doc = _json.loads(candidate_json)
        except (TypeError, ValueError):
            return None
        if not isinstance(doc, dict) or str(doc.get("schema", "")) != BackboneServicer.ASSIGNMENT_RESOLVE_SCHEMA:
            return None
        return doc

    def _pending_adoption_shape(self, run_id: str, pen):
        """(slot, adopter, block_term) of the single-block ADOPTION ``pen`` moves vs
        its own durable parent, or (None, None, reason)."""
        import json as _json

        from mesh.runtime.owner_assignment import (
            OwnerAssignment,
            assignment_digest,
            identity_assignment,
        )

        parent = None
        parent_json = self.store.load_assignment_json_by_digest(run_id, str(pen.prev_digest))
        if parent_json:
            try:
                parent = OwnerAssignment.from_json_dict(_json.loads(parent_json))
            except Exception:  # noqa: BLE001
                parent = None
        if parent is None:
            ident = identity_assignment(
                run_id=str(pen.run_id), generation=str(pen.generation),
                owner_modulus=int(pen.owner_modulus), node_span=int(pen.node_span),
            )
            if assignment_digest(ident) == str(pen.prev_digest):
                parent = ident
        if parent is None:
            return None, None, "parent_unknown"
        moved = [
            blk for blk in range(len(pen.checkpoint_slot_to_node))
            if pen.node_of(blk) != parent.node_of(blk)
            or (blk in parent.retired_slot_set and blk not in pen.retired_slot_set)
        ]
        if len(moved) != 1:
            return None, None, f"not_an_adoption:moved={moved}"
        slot = int(moved[0])
        return slot, int(pen.node_of(slot)), max(int(pen.term_of(s)) for s in pen.block_slots(slot))

    def _resolve_assignment(self, request, doc, context):
        """AUTHORITATIVE, digest-specific outcome of one assignment attempt, with an
        optional ATOMIC conditional abandonment (2026-09-23 slot-13 review P0).

        ``doc``: {"schema": "assignment_resolve:1", "digest": D, "burn_if_absent":
        bool, "abandon": directive | absent, "requested_by": str}. Answered ONLY by
        the assignment authority (a mirror forwards and never answers from its own
        replica; an unreachable authority is UNAVAILABLE -- the caller retains its
        attempt). The answer rides ``AssignmentDecision.standing_json`` as an
        ``assignment_status:1`` record: ``status`` pending | active |
        superseded_active | burned | absent (store.resolve_assignment), plus
        ``abandoned`` when THIS call withdrew D.

        ``burn_if_absent``: an attempt whose proposal outcome is unknown and that
        the authority never held is TOMBSTONED (a late/in-flight proposal of it
        then loses the CAS), so "absent" becomes final.

        ``abandon``: withdraw D iff it is still the standing PENDING, in one store
        transaction (a late ActivateAssignment of D is refused afterwards; an
        activation that won the race first is reported ``active``). Two proofs:
        ``promotion_retry:1`` -- the ADOPTER abandons its own attempt (``node`` =
        the PENDING's adopter); the authority then writes the adopter's
        ``promotion_retry:slot=S`` head itself -- and ``adopter_fence:1`` -- the
        COORDINATOR fences a dead adopter's PENDING without fabricating a trainer
        directive (a non-empty death ``proof``); the authority writes
        ``adopter_fence:slot=S``. Both need ``term_floor`` above the block's term in
        the PENDING (the next adoption of the block carries a strictly higher term);
        the store records it as the block's withdrawal floor."""
        import json as _json

        from mesh.runtime.owner_assignment import OwnerAssignment, assignment_digest

        digest = str(doc.get("digest") or "")
        if not digest or digest != str(request.prev_digest):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "resolve_digest_mismatch")
        abandon = doc.get("abandon")
        if abandon is not None and not isinstance(abandon, dict):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "resolve_abandon_malformed")
        requested_by = str(doc.get("requested_by") or "")[:60]
        if self.backbone_self != self._assignment_authority():
            st = self._peer_stub(self._assignment_authority())
            decision = self._forward_to_authority(
                context, lambda: st.ProposeAssignment(request, timeout=15.0)
            )
            try:
                answer = _json.loads(decision.standing_json or "{}")
            except ValueError:
                answer = {}
            if self.store is not None and isinstance(answer, dict) and answer.get("status") == "burned":
                # the authority's burn is final: this replica never serves D as
                # PENDING again (a delayed install is refused by the local marker)
                lock = getattr(self, "_assignment_mirror_lock", None)
                if lock is None:
                    import threading as _threading

                    lock = self._assignment_mirror_lock = _threading.Lock()
                try:
                    with lock:
                        self.store.withdraw_pending_assignment(
                            request.run_id, digest, "",
                            reason="mirror_follow_resolve:" + str(answer.get("burned_by", ""))[:40],
                            requested_by=requested_by,
                        )
                except Exception:  # noqa: BLE001 - the pull below still follows the authority
                    logger.exception("resolve mirror apply failed for %s", request.run_id)
                self._holder_cache_invalidate(request.run_id)
                cache = getattr(self, "_pending_fence_cache", None)
                if cache:
                    cache.pop(request.run_id, None)
            self._mirror_from_authority(request.run_id)
            return decision
        if self.store is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "resolve_unsupported:no durable assignment store")
        abandoned = False
        if abandon is not None:
            _active_json, pending_json = self.store.load_assignments(request.run_id)
            pen = None
            if pending_json:
                try:
                    pen = OwnerAssignment.from_json_dict(_json.loads(pending_json))
                except Exception:  # noqa: BLE001
                    pen = None
            if pen is not None and assignment_digest(pen) == digest:
                slot, adopter, block_term = self._pending_adoption_shape(request.run_id, pen)
                problems = []
                if slot is None:
                    problems.append(str(block_term))
                schema = str(abandon.get("schema", ""))
                if schema not in ("promotion_retry:1", self.ADOPTER_FENCE_SCHEMA):
                    problems.append(f"schema={schema!r}")
                if str(abandon.get("against_digest", "")) != digest:
                    problems.append("against_digest!=digest")
                try:
                    if slot is not None:
                        if int(abandon.get("checkpoint_slot", -1)) != slot:
                            problems.append(f"checkpoint_slot={abandon.get('checkpoint_slot')}!={slot}")
                        if int(abandon.get("node", -1)) != adopter:
                            problems.append(f"node={abandon.get('node')}!=adopter {adopter}")
                        if int(abandon.get("term_floor", 0) or 0) <= int(block_term):
                            problems.append(f"term_floor={abandon.get('term_floor')}<=block term {block_term}")
                except (TypeError, ValueError) as exc:
                    problems.append(f"malformed:{exc}")
                if schema == self.ADOPTER_FENCE_SCHEMA and not (
                    isinstance(abandon.get("proof"), dict) and abandon.get("proof")
                ):
                    problems.append("fence_without_death_proof")
                if problems:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "resolve_abandon_invalid:" + ";".join(problems)[:200],
                    )
                directive_json = _json.dumps(abandon, sort_keys=True)
                head_key = (
                    f"adopter_fence:slot={slot}" if schema == self.ADOPTER_FENCE_SCHEMA
                    else f"promotion_retry:slot={slot}"
                )
                head_record = dict(abandon, writer_term=int(abandon.get("term_floor", 0) or 0))
                # the abandonment head commits IN the withdrawal transaction: a crash can
                # never leave the PENDING withdrawn without the directive/fence the
                # coordinator recovers from (review round 2 P1)
                out = self.store.withdraw_pending_assignment(
                    request.run_id, digest, directive_json,
                    reason=("adopter_fenced" if schema == self.ADOPTER_FENCE_SCHEMA else "adopter_abandoned"),
                    requested_by=requested_by, now=time.time(),
                    head=(head_key, _json.dumps(head_record, sort_keys=True), int(head_record["writer_term"])),
                )
                abandoned = bool(out.get("withdrawn")) and not bool(out.get("already"))
                if abandoned:
                    self._holder_cache_invalidate(request.run_id)
                    cache = getattr(self, "_pending_fence_cache", None)
                    if cache:
                        cache.pop(request.run_id, None)
                    logger.warning(
                        "assignment abandonment run=%s digest=%s slot=%s adopter=%s term_floor=%s kind=%s by=%s",
                        request.run_id, digest[:16], slot, adopter, abandon.get("term_floor"), schema, requested_by,
                    )
            elif digest in self.store.load_burned_assignments(request.run_id):
                # REPLAY of an abandonment that already withdrew D (a lost reply, a crash
                # after the commit): repair its head if a pre-upgrade authority wrote none
                try:
                    _slot = int(abandon.get("checkpoint_slot", -1))
                    _schema = str(abandon.get("schema", ""))
                    _key = (f"adopter_fence:slot={_slot}" if _schema == self.ADOPTER_FENCE_SCHEMA
                            else f"promotion_retry:slot={_slot}")
                    _head = dict(abandon, writer_term=int(abandon.get("term_floor", 0) or 0))
                    if self.store.repair_withdrawal_head(
                        request.run_id, digest, (_key, _json.dumps(_head, sort_keys=True), int(_head["writer_term"])),
                    ):
                        self._record("assignment_abandon_head_repaired")
                except Exception:  # noqa: BLE001 - replayed again by the caller
                    logger.exception("abandonment head repair failed for %s", request.run_id)
        tombstone_head = None
        if abandon is not None and str(abandon.get("schema", "")) == "promotion_retry:1" \
                and str(abandon.get("against_digest", "")) == digest:
            # an adopter abandoning an attempt whose proposal never landed: the
            # tombstone and its retry directive commit together (store.resolve_assignment)
            try:
                _slot = int(abandon.get("checkpoint_slot", -1))
                _floor = int(abandon.get("term_floor", 0) or 0)
                if _slot >= 0 and _floor > 0:
                    tombstone_head = (
                        f"promotion_retry:slot={_slot}",
                        _json.dumps(dict(abandon, writer_term=_floor), sort_keys=True), _floor,
                    )
            except (TypeError, ValueError):
                tombstone_head = None
        status = self.store.resolve_assignment(
            request.run_id, digest,
            burn_if_absent=bool(doc.get("burn_if_absent")) or abandon is not None,
            now=time.time(), head=tombstone_head,
        )
        try:
            status["withdrawal_floors"] = {str(k): int(v) for k, v in self.store.load_withdrawal_floors(request.run_id).items()}
        except Exception:  # noqa: BLE001 - informational
            status["withdrawal_floors"] = {}
        record = dict(
            status, schema=self.ASSIGNMENT_STATUS_SCHEMA, abandoned=bool(abandoned),
            authority=str(self.backbone_self or ""),
        )
        self._record(f"assignment_resolve_{status.get('status')}")
        return pb.AssignmentDecision(won=True, standing_json=_json.dumps(record, sort_keys=True))

    # -- B5 withdrawal of a burned PENDING (2026-09-12) -----------------------
    ASSIGNMENT_WITHDRAW_SCHEMA = "assignment_withdraw:1"

    @staticmethod
    def _parse_assignment_withdrawal(candidate_json):
        """The withdrawal document carried in ``AssignmentPropose.candidate_json``
        (``assignment_withdraw:1``; the proto is frozen, so a withdrawal is a
        proposal whose candidate is this document), or None for a record."""
        import json as _json

        try:
            doc = _json.loads(candidate_json)
        except (TypeError, ValueError):
            return None
        if not isinstance(doc, dict):
            return None
        if str(doc.get("schema", "")) != BackboneServicer.ASSIGNMENT_WITHDRAW_SCHEMA:
            return None
        return doc

    def _withdraw_pending_assignment(self, request, doc, context):
        """WITHDRAW the standing PENDING named by ``prev_digest`` (r2 P0-4 left
        a burned PENDING -- its adopter published ``promotion_retry:slot=S``
        and abandoned it -- standing forever when no replacement adopter
        exists: it took the relay's single PENDING slot and every other
        block's FENCE/RETIRE waited). Proof, all verified at the authority:
        the standing PENDING is exactly the withdrawn digest; the request's
        directive is the adopter's ``promotion_retry:1`` record naming that
        digest, the block the PENDING moves (vs its own parent), the
        PENDING's adopter node and a ``term_floor`` ABOVE the block's term
        in the PENDING (the writer-term check: the next adoption of the
        block carries a strictly higher term); and the authority's durable
        ``promotion_retry:slot=S`` head corroborates the directive (the
        adopter itself published the abandonment). Idempotent: a digest
        already withdrawn/burned answers won=True with no PENDING standing.
        Mirrors forward to the authority and, on success, apply the same
        withdrawal to their replica (the monotonic mirror install keeps a
        newer local PENDING on purpose, so a pull-through alone would serve
        the withdrawn record forever). Audited in the store
        (``assignment_withdrawals``)."""
        import json as _json

        from mesh.runtime.owner_assignment import (
            OwnerAssignment,
            assignment_digest,
            identity_assignment,
        )

        digest = str(doc.get("digest") or "")
        if not digest or digest != str(request.prev_digest):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "withdraw_digest_mismatch:document and prev_digest disagree",
            )
        directive = doc.get("directive")
        if not isinstance(directive, dict):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "withdraw_directive_missing",
            )
        reason = str(doc.get("reason") or "")[:120]
        requested_by = str(doc.get("requested_by") or "")[:60]
        directive_json = _json.dumps(directive, sort_keys=True)
        if self.backbone_self != self._assignment_authority():
            st = self._peer_stub(self._assignment_authority())
            try:
                decision = st.ProposeAssignment(request, timeout=15.0)
            except grpc.RpcError as exc:
                # The authority REFUSED the withdrawal (D is not a standing PENDING: it
                # ACTIVATED, another record stands, the directive is unattested...): the
                # mirror's replica is untouched -- it was never read, let alone burned --
                # and the refusal reaches the client with the authority's own status and
                # ``withdraw_*`` detail instead of an opaque UNKNOWN (a replayed fan-out
                # after the activation is a no-op everywhere; pinned by
                # tests/runtime/test_backbone_assignment_withdraw.py).
                code = exc.code() if callable(getattr(exc, "code", None)) else grpc.StatusCode.UNAVAILABLE
                detail = exc.details() if callable(getattr(exc, "details", None)) else repr(exc)
                context.abort(code, str(detail or "")[:400])
            if not decision.won or self.store is None:
                self._mirror_from_authority(request.run_id)
                return decision
            # The authority withdrew D. This replica may hold D, an ANCESTOR of D it
            # mirrored before the retry chained onto it, or nothing: whatever local
            # PENDING the authority no longer serves is resolved here (burned locally,
            # so a delayed install never resurrects it). The mirror acknowledges the
            # withdrawal only when its replica is clean afterwards -- an unapplied
            # withdrawal must never be reported as spread (Review round 2 #4).
            applied = True
            lock = getattr(self, "_assignment_mirror_lock", None)
            if lock is None:
                import threading as _threading

                lock = self._assignment_mirror_lock = _threading.Lock()
            try:
                # Under the mirror mutex (Review round 3 #2): no concurrent mirror install
                # can land a NEWER valid pending between the authority read and the local
                # resolution below, so a local pending the authority (read inside the lock)
                # does not serve is stale by construction -- D, an ancestor, or a superseded
                # rival -- never a fresh proposal.
                with lock:
                    self.store.withdraw_pending_assignment(
                        request.run_id, digest, directive_json,
                        reason=reason, requested_by=requested_by,
                    )
                    remote = st.GetAssignment(pb.AssignmentQuery(run_id=request.run_id), timeout=10.0)
                    remote_pending = ""
                    remote_active = ""
                    if remote.pending_json:
                        try:
                            remote_pending = assignment_digest(OwnerAssignment.from_json_dict(_json.loads(remote.pending_json)))
                        except Exception:  # noqa: BLE001
                            remote_pending = ""
                    if remote.active_json:
                        try:
                            remote_active = assignment_digest(OwnerAssignment.from_json_dict(_json.loads(remote.active_json)))
                        except Exception:  # noqa: BLE001
                            remote_active = ""
                    _active_local, local_pending = self.store.load_assignments(request.run_id)
                    if local_pending:
                        local_digest = ""
                        try:
                            local_digest = assignment_digest(OwnerAssignment.from_json_dict(_json.loads(local_pending)))
                        except Exception:  # noqa: BLE001
                            local_digest = ""
                        # a local pending the authority already ACTIVATED is not stale: the
                        # install below flips it active (Review round 4 #1)
                        if local_digest and local_digest != remote_pending and local_digest != remote_active:
                            self.store.withdraw_pending_assignment(
                                request.run_id, local_digest, "",
                                reason="mirror_follow_withdrawal:" + digest[:16], requested_by=requested_by,
                            )
                            _active_local, local_pending = self.store.load_assignments(request.run_id)
                            if local_pending:
                                applied = False
                    self._mirror_assignment_state_locked(request.run_id, remote.active_json, remote.pending_json)
            except Exception:  # noqa: BLE001 - the replica could not be verified clean: say so
                logger.exception("withdrawal mirror apply failed for %s", request.run_id)
                applied = False
            self._holder_cache_invalidate(request.run_id)
            cache = getattr(self, "_pending_fence_cache", None)
            if cache:
                cache.pop(request.run_id, None)
            if not applied:
                _a, _p = self.store.load_assignments(request.run_id)
                return pb.AssignmentDecision(won=False, standing_json=_p or _a)
            return decision
        if self.store is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "withdraw_unsupported:no durable assignment store",
            )
        active_json, pending_json = self.store.load_assignments(request.run_id)
        if not pending_json:
            if digest in self.store.load_burned_assignments(request.run_id):
                return pb.AssignmentDecision(won=True, standing_json=active_json)
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_no_pending:{digest}",
            )
        try:
            pen = OwnerAssignment.from_json_dict(_json.loads(pending_json))
        except Exception as exc:  # noqa: BLE001
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_pending_unreadable:{exc!r}"[:200],
            )
        standing = assignment_digest(pen)
        if standing != digest:
            if digest in self.store.load_burned_assignments(request.run_id):
                # already withdrawn/burned (ANOTHER pending stands now, untouched): the
                # withdrawal of THIS digest is a fact -- idempotent success, so a mirror
                # replaying it still applies the withdrawal to its own replica
                return pb.AssignmentDecision(won=True, standing_json=active_json)
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_digest_mismatch:standing={standing}",
            )
        parent = None
        parent_json = self.store.load_assignment_json_by_digest(
            request.run_id, str(pen.prev_digest)
        )
        if parent_json:
            try:
                parent = OwnerAssignment.from_json_dict(_json.loads(parent_json))
            except Exception:  # noqa: BLE001
                parent = None
        if parent is None:
            ident = identity_assignment(
                run_id=str(pen.run_id), generation=str(pen.generation),
                owner_modulus=int(pen.owner_modulus), node_span=int(pen.node_span),
            )
            if assignment_digest(ident) == str(pen.prev_digest):
                parent = ident
        if parent is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "withdraw_parent_unknown:the PENDING's parent is not durable here",
            )
        blocks = len(pen.checkpoint_slot_to_node)
        moved = [
            blk for blk in range(blocks)
            if pen.node_of(blk) != parent.node_of(blk)
            or (blk in parent.retired_slot_set and blk not in pen.retired_slot_set)
        ]
        if len(moved) != 1:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_not_an_adoption:moved={moved} (only a burned single-block adoption is withdrawable)",
            )
        slot = int(moved[0])
        adopter = int(pen.node_of(slot))
        block_term = max(int(pen.term_of(s)) for s in pen.block_slots(slot))
        problems = []
        if str(directive.get("schema", "")) != "promotion_retry:1":
            problems.append(f"schema={directive.get('schema')!r}")
        if str(directive.get("against_digest", "")) != digest:
            problems.append("against_digest!=pending")
        try:
            if int(directive.get("checkpoint_slot", -1)) != slot:
                problems.append(f"checkpoint_slot={directive.get('checkpoint_slot')}!={slot}")
            if int(directive.get("node", -1)) != adopter:
                problems.append(f"node={directive.get('node')}!=adopter {adopter}")
            if int(directive.get("term_floor", 0) or 0) <= block_term:
                problems.append(f"term_floor={directive.get('term_floor')}<=block term {block_term}")
        except (TypeError, ValueError) as exc:
            problems.append(f"malformed:{exc}")
        if problems:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "withdraw_directive_invalid:" + ";".join(problems)[:200],
            )
        head_key = f"promotion_retry:slot={slot}"
        rows = self._load_promotion_heads(request.run_id, [head_key])
        head = None
        if rows:
            try:
                head = _json.loads(rows[0][1])
            except (TypeError, ValueError):
                head = None
        if not isinstance(head, dict) or (
            str(head.get("schema", "")) != "promotion_retry:1"
            or str(head.get("against_digest", "")) != digest
            or int(head.get("node", -1)) != adopter
            or int(head.get("checkpoint_slot", -1)) != slot
            or int(head.get("term_floor", 0) or 0) != int(directive.get("term_floor", 0) or 0)
        ):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_directive_unattested:{head_key} at the authority does not name this abandonment",
            )
        out = self.store.withdraw_pending_assignment(
            request.run_id, digest, directive_json,
            reason=reason, requested_by=requested_by, now=time.time(),
        )
        if not out.get("withdrawn"):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"withdraw_refused:{out.get('reason')}",
            )
        self._holder_cache_invalidate(request.run_id)
        cache = getattr(self, "_pending_fence_cache", None)
        if cache:
            cache.pop(request.run_id, None)
        logger.warning(
            "assignment withdrawal run=%s digest=%s slot=%d adopter=%d term_floor=%s by=%s reason=%s heads_gc=%s escrow_gc=%s",
            request.run_id, digest[:16], slot, adopter, directive.get("term_floor"), requested_by, reason,
            out.get("heads"), out.get("escrow"),
        )
        active_json, _pending = self.store.load_assignments(request.run_id)
        return pb.AssignmentDecision(won=True, standing_json=active_json)

    @_gen_gated
    def ActivateAssignment(self, request, context):
        from mesh.control.services import require_static_rpc
        require_static_rpc(self, context)  # A1 I-05 / AT-21, J §8.8 mount
        self._run(request.run_id)
        if self.backbone_self != self._assignment_authority():
            st = self._peer_stub(self._assignment_authority())
            state = self._forward_to_authority(
                context, lambda: st.ActivateAssignment(request, timeout=15.0)
            )
            # B13a: the forwarding relay follows the authority's post-
            # activation state immediately — its mirror flips to the new
            # ACTIVE and any stale pending fence lifts. Re-running the
            # (idempotent) activation against every relay is therefore
            # the ceremony's fence-spread step.
            self._mirror_assignment_state(
                request.run_id, state.active_json, state.pending_json
            )
            return state
        from mesh.runtime.owner_assignment import (
            OwnerAssignment,
            assignment_digest,
        )

        import json as _json

        active_json, pending_json = self.store.load_assignments(
            request.run_id
        )
        pen = None
        if pending_json:
            try:
                pen = OwnerAssignment.from_json_dict(
                    _json.loads(pending_json)
                )
            except Exception:
                logger.exception(
                    "pending assignment unparseable for %s", request.run_id
                )
        finality_used = None
        if pen is not None and assignment_digest(pen) == str(request.digest) and os.environ.get(
            "MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "1"
        ) == "1":
            # every ADOPTION activation needs the evidence bound to THIS digest at its
            # CAS -- whatever finality kind follows; a missing binding fails closed
            # (round 5 P0; no slot-head fallback under the production gate)
            _problem = self._adoption_binding_problem(request.run_id, pen)
            if _problem:
                self._record("assignment_activation_evidence_unbound")
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"adopter_evidence_unbound:{_problem}")
        if pen is not None and assignment_digest(pen) == str(request.digest):
            if int(request.at_step) < int(pen.activation_step):
                # The activation_step is the model-safe boundary the
                # proposal committed to; activating before the fleet
                # reports reaching it exposes the new writer mid-fold.
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"activation_step_not_reached:"
                    f"{request.at_step}<{pen.activation_step}",
                )
            # B13b, generalized (R1): `at_step` must carry FINALITY, never
            # an operator-typed number -- a finalized fleet-checkpoint step
            # visible in this relay's pub/sub records, an assignment-
            # finality CERTIFICATE (assignment_finality:slot=S, verified
            # against this relay's own attestation heads and the adopter's
            # evidence frontier), or genesis finality at step 0
            # (mesh/runtime/assignment_finality.py). Applies only to the
            # real PENDING->ACTIVE flip; idempotent re-activation of an
            # already-active digest is exempt (its finals may have aged
            # out of the mailbox TTL).
            if os.environ.get(
                "MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "1"
            ) == "1":
                from mesh.runtime.owner_assignment import (
                    AssignmentError,
                    identity_assignment,
                )

                parent = None
                parent_json = self.store.load_assignment_json_by_digest(
                    request.run_id, str(pen.prev_digest)
                )
                if parent_json:
                    try:
                        parent = OwnerAssignment.from_json_dict(
                            _json.loads(parent_json)
                        )
                    except Exception:  # noqa: BLE001
                        parent = None
                if parent is None:
                    parent = identity_assignment(
                        run_id=str(pen.run_id), generation=str(pen.generation),
                        owner_modulus=int(pen.owner_modulus),
                        node_span=int(pen.node_span),
                    )
                try:
                    finality_kind, finality_detail = self._assignment_finality(
                        request.run_id, pen, parent, int(request.at_step)
                    )
                except AssignmentError as exc:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        f"at_step_not_finalized:{request.at_step} (no "
                        "finality for this step is visible on this relay: "
                        f"{exc}; activate AT the survivor commit's step, "
                        "publish an assignment-finality certificate, or set "
                        "MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE=0 for a "
                        "drill)",
                    )
                finality_used = (finality_kind, finality_detail, parent)
        ok = self.store.activate_assignment(
            request.run_id, str(request.digest)
        )
        if ok:
            self._holder_cache_invalidate(request.run_id)
            self._retire_outgoing_holders(request.run_id)
            if pen is not None and finality_used is not None:
                self._record_activation_finality(
                    request.run_id, pen, finality_used[2], finality_used[0],
                    int(request.at_step), finality_used[1],
                )
            if pen is not None and assignment_digest(pen) == str(
                request.digest
            ):
                # C6 (A0 tap): journal the revision change AFTER the
                # durable flip — the terminal-notify post-commit pattern.
                # Real PENDING->ACTIVE only; idempotent re-activations
                # (pen is None) never re-emit. Notify-only, never raises.
                tap = getattr(self.store, "journal_tap", None)
                if tap is not None:
                    tap.notify_assignment(
                        request.run_id, int(pen.revision),
                        str(request.digest),
                    )
        if not ok:
            # Unknown digest or a superseded/stale pending: refuse loudly
            # instead of returning state the caller may mistake for
            # success (a superseded parent must never activate).
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"activate_refused:{request.digest}",
            )
        active, pending = self.store.load_assignments(request.run_id)
        return pb.AssignmentState(active_json=active, pending_json=pending)

    # -- promotion heads without a persistent store (tests / ephemeral relays) --
    # Production relays always run with a store; a store-less backbone used to
    # raise AttributeError inside the RPC ("'NoneType' object has no attribute
    # 'load_promotion_heads'"). Keep the same term-monotonic contract in RAM.
    def _mem_promotion_heads(self, run_id):
        mem = getattr(self, "_promotion_heads_mem", None)
        if mem is None:
            mem = self._promotion_heads_mem = {}
        return mem.setdefault(str(run_id), {})

    @staticmethod
    def _promotion_head_term(record_json):
        try:
            import json as _json
            return int(_json.loads(record_json).get("writer_term", 0) or 0)
        except Exception:  # noqa: BLE001 - a malformed record never wins a term race
            return 0

    def _put_promotion_heads(self, run_id, items, now):
        if self.store is not None:
            return self.store.put_promotion_heads(run_id, items, now)
        from mesh.runtime.backbone.store import is_reserved_head_key

        items = [(k, j) for k, j in items if not is_reserved_head_key(str(k))]
        heads = self._mem_promotion_heads(run_id)
        out = []
        for key, record_json in items:
            standing = heads.get(key)
            if standing is not None and self._promotion_head_term(record_json) < self._promotion_head_term(standing):
                out.append((key, standing))
                continue
            heads[key] = record_json
            out.append((key, record_json))
        return out

    def _load_promotion_heads(self, run_id, keys=None):
        if self.store is not None:
            return self.store.load_promotion_heads(run_id, keys)
        heads = self._mem_promotion_heads(run_id)
        if keys:
            return [(k, heads[k]) for k in keys if k in heads]
        return sorted(heads.items())

    @_gen_gated
    def PutPromotionHeads(self, request, context):
        """Durable per-key promotion heads (B5 step 8, r2 P0-6): term-
        monotonic, batched atomically at the assignment authority."""
        from mesh.control.services import require_static_rpc
        require_static_rpc(self, context)  # A1 I-05 / AT-21, J §8.8 mount
        self._run(request.run_id)
        if self.backbone_self != self._assignment_authority():
            st = self._peer_stub(self._assignment_authority())
            return st.PutPromotionHeads(request, timeout=15.0)
        if self.store is not None and any(
            str(it.key).startswith("adoption_evidence:slot=") and ":digest=" not in str(it.key) for it in request.items
        ):
            # a new slot-evidence write must never erase the only record of a standing
            # PENDING's accepted evidence: bind it to that digest first (round 3 P0-4)
            self._bind_standing_pending_evidence(request.run_id)
        out = self._put_promotion_heads(
            request.run_id,
            [(it.key, it.record_json) for it in request.items],
            time.time(),
        )
        return pb.PromotionHeadState(
            items=[
                pb.PromotionHeadItem(key=k, record_json=j) for k, j in out
            ]
        )

    @_gen_gated
    def GetPromotionHeads(self, request, context):
        """Promotion heads for ``request.keys`` (all when empty).

        INVARIANT (pinned by tests/runtime/test_backbone_assignment_withdraw.py
        ``test_mirror_never_stores_promotion_heads_and_serves_the_authority_live``):
        a NON-authority relay never STORES a promotion head. PutPromotionHeads
        forwards every write to the assignment authority; ActivateAssignment --
        the only direct store writer (_record_activation_finality) -- forwards
        too; mirror_assignments replicates assignment records only; a withdrawal
        applied on a mirror only DELETES heads. So the local read below is empty
        on a mirror and its answer is the authority's LIVE head (or UNAVAILABLE):
        an equal-term replacement (a retraction ``mode=withdrawn`` / tombstone
        ``abandoned`` keeps the writer term) can never be shadowed by a stale
        mirror copy, whichever relay a client dials and in whatever order a
        client unions the relays (promotion_relay.PromotionRelaySurface.get_heads
        ties go to the later relay; owner_failover.RelayAssignmentClient reads
        the first relay that answers). The relay list is validated identical
        fleet-wide, so the authority cannot silently change identity under a
        live store. ``relay_progress:`` rows are per-relay observations,
        synthesized and never stored."""
        self._run(request.run_id)
        # A local relay may hold only a stale subset of a checkpoint wave.
        # Read its immutable records at the same authority that accepted writes.
        if request.keys and all(str(k).startswith(("fleet_checkpoint:", "fleet_snapshot_active:")) for k in request.keys):
            if self.backbone_self != self._assignment_authority():
                return self._peer_stub(self._assignment_authority()).GetPromotionHeads(
                    request, timeout=10.0)
        # R2: ``relay_progress:node=<N>`` keys are synthesized from this
        # relay's in-memory last-accepted-write clocks (never stored, never
        # forwarded): the coordinator unions them across relays.
        # ``identity_fence:`` (join identity classifier, ops/fleet/join_node.py
        # --box-of / --vacated-owner, 2026-09-23): this relay's durable
        # promotion retirements {composer: reason} and its current lane fence
        # (composers + nodes), synthesized READ-ONLY per relay like
        # ``relay_progress:`` -- never stored, never forwarded.
        progress_keys = [k for k in request.keys if str(k).startswith("relay_progress:")]
        fence_keys = [k for k in request.keys if str(k).startswith("identity_fence:")]
        stored_keys = [k for k in request.keys
                       if not str(k).startswith(("relay_progress:", "identity_fence:"))]
        if (progress_keys or fence_keys) and not stored_keys:
            return pb.PromotionHeadState(
                items=[
                    pb.PromotionHeadItem(key=k, record_json=j)
                    for k, j in (self._relay_progress_heads(request.run_id, progress_keys)
                                 + self._identity_fence_heads(request.run_id, fence_keys))
                ]
            )
        rows = self._load_promotion_heads(
            request.run_id, stored_keys or None
        )
        if progress_keys:
            rows = list(rows) + self._relay_progress_heads(request.run_id, progress_keys)
        if fence_keys:
            rows = list(rows) + self._identity_fence_heads(request.run_id, fence_keys)
        if not rows and self.backbone_self != self._assignment_authority():
            try:
                st = self._peer_stub(self._assignment_authority())
                return st.GetPromotionHeads(request, timeout=10.0)
            except grpc.RpcError:
                context.abort(
                    grpc.StatusCode.UNAVAILABLE,
                    "promotion_head_authority_unreachable",
                )
        return pb.PromotionHeadState(
            items=[
                pb.PromotionHeadItem(key=k, record_json=j) for k, j in rows
            ]
        )

    def _identity_fence_heads(self, run_id: str, keys) -> list:  # noqa: C901 - one record
        """[(key, record_json)] for ``identity_fence:`` keys (GetPromotionHeads):
        {"schema": "identity_fence:1", "relay", "retired": {cid: reason},
        "fenced_composers", "fenced_nodes"} -- exactly what Register
        (``composer_retired_by_promotion``) and the lane fences
        (``_lane_fence_node`` / ``_lane_fence_composer``) refuse. Read-only; a
        failed read yields NO item (the client treats that as unknown)."""
        if not keys or self.store is None:
            return []
        import json as _json

        try:
            verdicts = self.store.load_retired_member_verdicts(run_id)
            composers, nodes = self._lane_fenced(run_id)
            registered = {}
            for row in self.store.load_members(run_id):
                registered[int(row["composer_id"])] = int(row["node_id"])
            state = self._runs.get(run_id)
            if state is not None:
                with state.lock:
                    for cid, member in state.members.items():
                        registered.setdefault(int(cid), int(getattr(member, "node_id", -1)))
        except Exception:  # noqa: BLE001 - unknown, never "clean"
            logger.exception("identity fence read failed for %s", run_id)
            return []
        record = _json.dumps({
            "schema": "identity_fence:1", "relay": str(getattr(self, "backbone_self", "") or ""),
            "run_id": str(run_id),
            "retired": {str(int(c)): str(v.get("reason", "")) for c, v in sorted(verdicts.items())
                        if str(v.get("verdict", "")) != "cooperative"},
            "verdicts": {str(int(c)): {"verdict": str(v.get("verdict", "")), "node": int(v.get("node", -1)),
                                       "term": int(v.get("term", -1))} for c, v in sorted(verdicts.items())},
            "registered": {str(int(c)): int(n) for c, n in sorted(registered.items())},
            "fenced_composers": sorted(int(c) for c in composers), "fenced_nodes": sorted(int(n) for n in nodes),
            "lane_fences_enabled": bool(self._lane_fences_enabled()),
        }, sort_keys=True)
        return [(k, record) for k in keys]

    @_gen_gated
    def EscrowKeyframe(self, request, context):
        """Non-TTL escrow of one promotion keyframe (B5 step 7). Stored
        on the RECEIVING relay — the executor fans out to its durability
        quorum itself and binds each receipt's serving_uuid."""
        self._refuse_unauthenticated_lane(context, "EscrowKeyframe")
        self._run(request.run_id)
        try:
            cid = self.store.escrow_keyframe(
                request.run_id, request.key, bytes(request.payload),
                request.binding_json, time.time(),
            )
        except ValueError as exc:
            return pb.EscrowReceiptMsg(
                accepted=False, error=str(exc),
                serving_uuid=self.serving_uuid,
            )
        return pb.EscrowReceiptMsg(
            accepted=True, cid=cid, serving_uuid=self.serving_uuid
        )

    @_gen_gated
    def ReleaseEscrow(self, request, context):
        self._refuse_unauthenticated_lane(context, "ReleaseEscrow")
        self._run(request.run_id)
        from mesh.runtime.backbone.store import split_escrow_release_key

        key, bound_digest = split_escrow_release_key(str(request.key))
        released = self.store.release_escrow(
            request.run_id, key, digest=bound_digest
        ) if bound_digest else self.store.release_escrow(request.run_id, key)
        return pb.EscrowReleaseAck(released=int(released))

    # ---- pack-free hydration heads (HYDRATION_DESIGN.md) ----
    # Per-relay state, deliberately NOT authority-forwarded like promotion
    # heads: passive capture sees every state fan-out on every region's
    # relay, and the owner refresh lane publishes to each relay it dials.
    # A joiner queries its regional relay and unions others only on gaps.

    @staticmethod
    def _keyframe_head_item(head: dict) -> "pb.KeyframeHeadItem":
        return pb.KeyframeHeadItem(
            wire_key=str(head["wire_key"]),
            base_version=int(head["base_version"]),
            scale_version=int(head["scale_version"]),
            writer_term=int(head["writer_term"]),
            state_checksum=str(head["state_checksum"]),
            cid=str(head["cid"]),
            nbytes=int(head["nbytes"]),
            source_step=int(head["source_step"]),
            updated_at=float(head["updated_at"]),
            membership_epoch=int(head["membership_epoch"]),
            tail_epoch=int(head["tail_epoch"]),
            tail_term=int(head["tail_term"]),
            tail_version=int(head["tail_version"]),
            tail_checksum=str(head["tail_checksum"]),
            tail_updated_at=float(head["tail_updated_at"]),
        )

    def _dyn_relay_runtime_for_run(self, run_id: str):
        disp = getattr(self, "dyn_dispatcher", None)
        ctx = getattr(disp, "context", None) if disp is not None else None
        rt = getattr(ctx, "relay_runtime", None) if ctx is not None else None
        if rt is None:
            return None, None
        ro = getattr(rt, "ro", None)
        if not isinstance(ro, dict) or str(ro.get("run_id", "")) != str(run_id):
            return None, None
        if ro.get("trunk_authority") != "legacy_home":
            return None, None
        lth = ro.get("legacy_trunk_home")
        if not isinstance(lth, dict) or not bool(lth.get("expert_lane", False)):
            return None, None
        return rt, ro

    @staticmethod
    def _extract_writer_auth_bytes(header, context) -> bytes | None:
        raw = getattr(header, "signed_rpc_auth", None) if header is not None else None
        if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
            return bytes(raw)
        if context is not None and hasattr(context, "invocation_metadata"):
            from mesh.control.ownership_epoch import WRITER_AUTH_METADATA_KEY

            try:
                for k, v in context.invocation_metadata() or ():
                    if str(k).lower() == WRITER_AUTH_METADATA_KEY and v:
                        return bytes(v) if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")
            except Exception:  # noqa: BLE001
                pass
        return None

    @staticmethod
    def _extract_int_metadata(context, key: str) -> int | None:
        if context is None or not hasattr(context, "invocation_metadata"):
            return None
        try:
            for k, v in context.invocation_metadata() or ():
                if str(k).lower() == key:
                    return int(v)
        except Exception:  # noqa: BLE001
            return None
        return None

    @staticmethod
    def _dyn_current_head_seq(rt) -> int:
        try:
            cur_head = rt.current_head() if hasattr(rt, "current_head") else None
            if cur_head is not None and isinstance(getattr(cur_head, "head", None), dict):
                return int(cur_head.head.get("seq", 0) or 0)
        except Exception:  # noqa: BLE001
            pass
        return 0

    def _dyn_resolve_epoch_at_store_rev(self, run_id: str, *, use_read_cache: bool = False):
        """Revision-bound, fail-closed verified ownership epoch chain reader.

        Returns ``(err, active_ep, chain, store_rev, head_seq)``:
        - ``err == "disabled"`` when ownership epochs are NOT sealed in RunObject.
        - On writes (``use_read_cache=False``), ALWAYS reads ``epoch/latest`` from the
          control store at the request's current revision (skipping Ed25519 re-verify
          only when the bytes are byte-identical to our highest verified epoch).
        - NEVER falls back below the highest verified epoch, NEVER falls back to
          genesis owners or ``own/<block>`` rows.
        - Enforces ``effective_head_seq`` against ``current_head().head['seq']``.
        """
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return "disabled", None, [], 0, 0
        from mesh.control import schema as _S
        from mesh.control.ownership_epoch import (
            EPOCH_LATEST_KEY,
            dynamic_ownership_epochs_enabled,
            read_verified_epoch_chain,
            resolve_effective_epoch,
        )

        if not dynamic_ownership_epochs_enabled(ro):
            return "disabled", None, [], 0, 0

        lock = getattr(self, "_dyn_epoch_lock", None)
        if lock is None:
            lock = self._dyn_epoch_lock = threading.Lock()
        chains = getattr(self, "_dyn_epoch_chains", None)
        if chains is None:
            chains = self._dyn_epoch_chains = {}
        read_cache = getattr(self, "_dyn_epoch_read_cache", None)
        if read_cache is None:
            read_cache = self._dyn_epoch_read_cache = {}

        now = time.monotonic()
        with lock:
            existing_chain = list(chains.get(run_id, ()))
            rc = read_cache.get(run_id)
            if use_read_cache and rc is not None and (now - rc[0]) < 0.25 and existing_chain:
                store_rev = int(rc[1])
                head_seq = self._dyn_current_head_seq(rt)
                active_ep = resolve_effective_epoch(existing_chain, head_seq)
                if active_ep is None:
                    return "epoch_not_yet_effective", None, existing_chain, store_rev, head_seq
                return "", active_ep, existing_chain, store_rev, head_seq

        part = _S.Partition(str(run_id), "ownership")
        try:
            latest_row, store_rev = rt.store.get(part.key(EPOCH_LATEST_KEY))
        except Exception:  # noqa: BLE001
            logger.exception("dyn ownership epoch store read failed for %s", run_id)
            return "epoch_store_unavailable", None, existing_chain, 0, 0

        if latest_row is None:
            if existing_chain:
                logger.error("dyn ownership epoch/latest vanished below verified epoch %d for %s", existing_chain[-1].epoch, run_id)
                return "epoch_regression", None, existing_chain, int(store_rev), 0
            return "epoch_not_published", None, [], int(store_rev), 0

        prev_ep = existing_chain[-1] if existing_chain else None
        if prev_ep is not None and latest_row.value == prev_ep.signed_bytes:
            chain = existing_chain
        else:
            try:
                new_links, store_rev = read_verified_epoch_chain(
                    rt.store, ro, previous=prev_ep, revision=int(store_rev)
                )
            except Exception:  # noqa: BLE001
                logger.exception("dyn ownership epoch verification failed for %s", run_id)
                return "epoch_verification_failed", None, existing_chain, int(store_rev), 0
            chain = existing_chain + new_links
            with lock:
                cur = chains.get(run_id, [])
                if len(chain) >= len(cur):
                    chains[run_id] = list(chain)
                    read_cache[run_id] = (now, int(store_rev))
                else:
                    chain = list(cur)
        with lock:
            read_cache[run_id] = (now, int(store_rev))

        head_seq = self._dyn_current_head_seq(rt)
        active_ep = resolve_effective_epoch(chain, head_seq)
        if active_ep is None:
            return "epoch_not_yet_effective", None, chain, int(store_rev), head_seq
        return "", active_ep, chain, int(store_rev), head_seq

    def _dyn_ownership_epoch(self, run_id: str, *, force_refresh: bool = False):
        """Return the effective verified ownership epoch at the current store revision."""
        err, active_ep, _chain, _rev, _head_seq = self._dyn_resolve_epoch_at_store_rev(
            run_id, use_read_cache=(not force_refresh)
        )
        if err:
            return None
        return active_ep

    def _dyn_verify_writer_for_block(
        self,
        run_id: str,
        block: int,
        *,
        composer_id: int,
        claimed_term: int | None,
        payload: bytes | None,
        channel: str,
        auth_raw: bytes | None,
        out_verified: dict | None = None,
    ) -> str:
        """Fail-closed writer verification under dynamic ownership epochs.

        ``payload`` None: every check below except the comparison of the signed digest with the
        body (a relay's check on a stream's first frame; it is run again with the body).

        Checks:
        1. Signed writer identity + epoch + payload SHA-256 (Ed25519).
        2. Revision-bound epoch read from control store + effective_head_seq gate.
        3. Exact epoch match (refuses superseded epochs and not-yet-effective epochs).
        4. Writer identity (participant_id, incarnation, composer_id) & term match.
        5. Block write-role fence check at store_rev (+ prior-term fence check on failover).
        6. Open-admission record & revocation verification at store_rev.
        """
        err, active_ep, _chain, store_rev, head_seq = self._dyn_resolve_epoch_at_store_rev(
            run_id, use_read_cache=False
        )
        if err == "disabled":
            return "__DISABLED__"
        if err:
            return err
        assert active_ep is not None

        if not auth_raw:
            return "missing_writer_auth"
        from mesh.control import open_admission as _OA
        from mesh.control.ownership_epoch import (
            read_block_writer_fence,
            verify_writer_publish_auth,
        )
        from mesh.wire.status import DynError, DynStatus as _D

        try:
            auth = verify_writer_publish_auth(
                auth_raw,
                run_id=run_id,
                payload=payload,
                expected_composer_id=int(composer_id),
                expected_channel=channel,
            )
        except DynError as exc:
            logger.warning("writer auth refused for %s block=%d: %s", run_id, block, exc)
            return "invalid_writer_auth"

        if int(auth.epoch) < int(active_ep.epoch):
            return "superseded_epoch"
        if int(auth.epoch) > int(active_ep.epoch):
            return "epoch_not_yet_effective"

        entry = active_ep.block_entry(int(block))
        slot_term = int(entry["term"])

        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return "dyn_ownership_unavailable"

        # Fence check at store_rev BEFORE not_key_holder: refuse any fenced (pid, inc)
        # both during the pre-epoch fence window (block, slot_term) and after failover
        # commits (block, slot_term - 1) with the explicit 'writer_fenced' reason.
        try:
            cur_fence = read_block_writer_fence(rt.store, ro, int(block), slot_term, revision=store_rev)
        except Exception:  # noqa: BLE001
            logger.exception("corrupt or unreadable block fence for %s block=%d term=%d", run_id, block, slot_term)
            return "writer_fenced"
        if cur_fence is not None and (
            cur_fence.fenced_pid == auth.participant_id and int(cur_fence.fenced_inc) == int(auth.incarnation)
        ):
            return "writer_fenced"

        prev_fence = None
        if slot_term > 1:
            try:
                prev_fence = read_block_writer_fence(rt.store, ro, int(block), slot_term - 1, revision=store_rev)
            except Exception:  # noqa: BLE001
                logger.exception("corrupt prior block fence for %s block=%d term=%d", run_id, block, slot_term - 1)
                return "writer_fenced"
            if prev_fence is not None and (
                prev_fence.fenced_pid == auth.participant_id and int(prev_fence.fenced_inc) == int(auth.incarnation)
            ):
                return "writer_fenced"

        if entry["state"] != "ACTIVE":
            return "not_key_holder"
        if (
            auth.participant_id != str(entry["writer_pid"])
            or int(auth.incarnation) != int(entry["writer_inc"])
            or int(auth.composer_id) != int(entry["writer_composer_id"])
        ):
            return "not_key_holder"

        if claimed_term is not None:
            if int(claimed_term) > slot_term:
                return "term_above_slot"
            if int(claimed_term) < slot_term:
                return "term_below_slot"

        # Before a failover new writer may publish, the superseded old writer's term MUST be fenced in etcd
        # (unless the block was FROZEN / unowned in the preceding epoch, so no active writer existed at term-1).
        if entry["handoff_mode"] == "failover" and slot_term > 1:
            prev_was_active = True
            if int(active_ep.epoch) > 0 and len(_chain) > int(active_ep.epoch) - 1:
                prev_ep_rec = _chain[int(active_ep.epoch) - 1]
                if int(prev_ep_rec.epoch) == int(active_ep.epoch) - 1:
                    prev_was_active = prev_ep_rec.block_entry(int(block))["state"] == "ACTIVE"
            if prev_was_active and prev_fence is None:
                return "old_writer_unfenced"

        # Verify admission & non-revocation at store_rev when open_admission is enabled (zero exemptions).
        if _OA.is_enabled(ro):
            _hwm_p = getattr(rt, "open_admission_hwm_path", None)
            _head_p = getattr(rt, "signed_head_open_admit_log_head", None)
            if not callable(_head_p):
                _head_p = None
            oa_reader = _OA.OpenAdmissionStoreReader(
                rt.store, ro, hwm_path=_hwm_p, head_log_head_provider=_head_p,
            )
            try:
                if oa_reader.is_revoked(auth.participant_id, auth.incarnation, revision=store_rev):
                    return "writer_revoked"
                oa_reader.verify_participant(
                    auth.participant_id,
                    auth.incarnation,
                    node_pubkey=auth.node_pubkey,
                    revision=store_rev,
                )
            except DynError as exc:
                if exc.status == _D.REVOKED:
                    return "writer_revoked"
                return "writer_not_admitted"
            except Exception:  # noqa: BLE001
                logger.exception("admission verification failed for %s pid=%s", run_id, auth.participant_id[:12])
                return "writer_not_admitted"

        if out_verified is not None:
            out_verified.update(
                {
                    "participant_id": auth.participant_id,
                    "incarnation": int(auth.incarnation),
                    "composer_id": int(auth.composer_id),
                    "epoch": int(active_ep.epoch),
                    "term": int(slot_term),
                    "block": int(block),
                    "store_rev": int(store_rev),
                    "head_seq": int(head_seq),
                }
            )
        return ""

    def _record_verified_evl_writer(self, run_id: str, fields: dict, verified_meta: dict) -> None:
        """Record relay-verified signed writer identity for every admitted EVL state frame."""
        import json as _json

        rec = {
            "ts": round(time.time(), 3),
            "run_id": str(run_id),
            "wire_key": str(fields.get("wire_key", "")),
            "block": int(verified_meta["block"]),
            "epoch": int(verified_meta["epoch"]),
            "term": int(verified_meta["term"]),
            "writer_term": int(verified_meta["term"]),
            "version": int(fields.get("base_version", fields.get("new_version", 0)) or 0),
            "checksum": str(fields.get("state_checksum", fields.get("new_checksum", "")) or ""),
            "writer_pid": str(verified_meta["participant_id"]),
            "writer_inc": int(verified_meta["incarnation"]),
            "writer_composer_id": int(verified_meta["composer_id"]),
            "store_rev": int(verified_meta["store_rev"]),
        }
        lock = getattr(self, "_dyn_audit_lock", None)
        if lock is None:
            lock = self._dyn_audit_lock = threading.Lock()
        log_buf = getattr(self, "_dyn_verified_writer_audit", None)
        if log_buf is None:
            log_buf = self._dyn_verified_writer_audit = []
        with lock:
            if len(log_buf) < 100_000:
                log_buf.append(rec)
            store_path = getattr(self.store, "path", None)
            if store_path is not None and str(store_path) != ":memory:":
                try:
                    audit_path = os.path.join(
                        os.path.dirname(os.path.abspath(str(store_path))),
                        "evl_verified_writers.jsonl",
                    )
                    with open(audit_path, "a", encoding="utf-8") as fh:
                        fh.write(_json.dumps(rec, sort_keys=True) + "\n")
                except Exception:  # noqa: BLE001
                    logger.warning("failed to append evl_verified_writers.jsonl", exc_info=True)
        try:
            self._note_relay_observed_transfer(
                run_id,
                participant_id=str(verified_meta["participant_id"]),
                incarnation=int(verified_meta["incarnation"]),
                nbytes=max(1024, int(fields.get("payload_bytes", 65536) or 65536)),
                elapsed_s=0.01,
                grants_delta=0,
            )
        except Exception:  # noqa: BLE001
            pass

    def _note_relay_observed_transfer(
        self,
        run_id: str,
        *,
        participant_id: str,
        incarnation: int,
        nbytes: int,
        elapsed_s: float = 0.01,
        grants_delta: int = 0,
        force_flush: bool = False,
    ) -> None:
        """Record relay-observed transfer rate & session stability for dynamic owner promotion.

        Strictly gated on ``ownership_epochs.enabled=True`` (100% no-op when off) and
        throttled per participant (default every 5 s) so etcd is never loaded on hot RPCs.
        """
        if not participant_id:
            return
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None or getattr(rt, "store", None) is None:
            return
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if not dynamic_ownership_epochs_enabled(ro):
            return
        now = time.monotonic()
        now_ms = int(time.time() * 1000)
        lock = getattr(self, "_relay_obs_lock", None)
        if lock is None:
            lock = self._relay_obs_lock = threading.Lock()
        state_map = getattr(self, "_relay_obs_state", None)
        if state_map is None:
            state_map = self._relay_obs_state = {}
        key = (str(run_id), str(participant_id))
        flush_payload = None
        with lock:
            st = state_map.get(key)
            if st is None:
                st = {
                    "incarnation": int(incarnation),
                    "opened_ms": now_ms,
                    "bytes": 0,
                    "elapsed_s": 0.0,
                    "grants_delta": 0,
                    "flap_delta": 0,
                    "last_flush_mono": 0.0,
                }
                state_map[key] = st
            elif int(incarnation) > int(st["incarnation"]):
                st["incarnation"] = int(incarnation)
                st["flap_delta"] += 1
            st["bytes"] += max(0, int(nbytes))
            st["elapsed_s"] += max(1e-4, float(elapsed_s))
            st["grants_delta"] += max(0, int(grants_delta))
            if force_flush or (now - float(st["last_flush_mono"])) >= 5.0:
                bps = float(st["bytes"]) / max(1e-4, float(st["elapsed_s"]))
                flush_payload = (
                    int(st["incarnation"]),
                    int(st["opened_ms"]),
                    int(st["grants_delta"]),
                    bps,
                    int(st["flap_delta"]),
                )
                st["bytes"] = 0
                st["elapsed_s"] = 0.0
                st["grants_delta"] = 0
                st["flap_delta"] = 0
                st["last_flush_mono"] = now
        if flush_payload is not None:
            from mesh.control.ownership_planner import record_relay_observation

            inc_v, opened_v, g_delta, bps_v, f_delta = flush_payload
            record_relay_observation(
                rt.store,
                ro,
                participant_id=str(participant_id),
                incarnation=inc_v,
                completed_grants_delta=g_delta,
                measured_bytes_per_s=bps_v,
                session_opened_ms=opened_v,
                flap_count_delta=f_delta,
                observed_unix_ms=now_ms,
                relay_id=str(getattr(self, "self_endpoint", "") or "relay"),
            )

    def _dyn_ownership_epoch_assignment_json(self, run_id: str, *, context=None) -> str | None:
        """Serve cached verified signed ownership epoch (+ chain on request) via GetAssignment."""
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return None
        from mesh.control.ownership_epoch import (
            FROM_EPOCH_METADATA_KEY,
            HAVE_EPOCH_METADATA_KEY,
            dynamic_ownership_epochs_enabled,
            read_handoff_requests,
        )

        if not dynamic_ownership_epochs_enabled(ro):
            return None
        import base64 as _b64
        import json as _json

        err, _active_ep, chain, _store_rev, head_seq = self._dyn_resolve_epoch_at_store_rev(
            run_id, use_read_cache=True
        )
        # Refresh handoff requests with a short cache (0.25 s) to keep O(1) store reads per interval.
        req_cache = getattr(self, "_dyn_handoff_req_cache", None)
        if req_cache is None:
            req_cache = self._dyn_handoff_req_cache = {}
        now = time.monotonic()
        rc = req_cache.get(run_id)
        if rc is not None and (now - rc[0]) < 0.25:
            reqs = rc[1]
        else:
            try:
                reqs = read_handoff_requests(rt.store, run_id)
            except Exception:  # noqa: BLE001
                reqs = []
            req_cache[run_id] = (now, reqs)

        latest_ep = chain[-1] if chain else None
        if latest_ep is None and not reqs:
            return None

        have_epoch = self._extract_int_metadata(context, HAVE_EPOCH_METADATA_KEY)
        from_epoch = self._extract_int_metadata(context, FROM_EPOCH_METADATA_KEY)
        latest_num = int(latest_ep.epoch) if latest_ep is not None else -1

        # Compact reply when learner already holds latest_epoch and there are no handoff requests.
        if (
            have_epoch is not None
            and latest_ep is not None
            and int(have_epoch) == latest_num
            and not reqs
            and from_epoch is None
        ):
            return _json.dumps(
                {
                    "schema": "signed_ownership_epoch:1",
                    "epoch": latest_num,
                    "unchanged": True,
                    "current_head_seq": head_seq,
                    "handoff_requests": [],
                },
                sort_keys=True,
            )

        b64_cache = getattr(self, "_dyn_epoch_b64_cache", None)
        if b64_cache is None:
            b64_cache = self._dyn_epoch_b64_cache = {}

        def _b64_of(ep) -> str:
            key = (run_id, int(ep.epoch), ep.body_digest)
            val = b64_cache.get(key)
            if val is None:
                val = _b64.b64encode(ep.signed_bytes).decode("ascii")
                b64_cache[key] = val
            return val

        resp: dict = {
            "schema": "signed_ownership_epoch:1",
            "signed_epoch_b64": _b64_of(latest_ep) if latest_ep is not None else "",
            "epoch": latest_num,
            "current_head_seq": head_seq,
            "handoff_requests": reqs,
        }
        want_from: int | None = from_epoch
        if want_from is None and have_epoch is not None and latest_ep is not None and int(have_epoch) + 1 < latest_num:
            want_from = max(0, int(have_epoch) + 1)
        if want_from is not None and chain:
            resp["chain_b64"] = [_b64_of(ep) for ep in chain if int(ep.epoch) >= int(want_from)]
        return _json.dumps(resp, sort_keys=True)

    def _handle_ownership_handoff_bundle(
        self, run_id: str, channel: str, header, payload: bytes, blake_digest: str, *, context=None
    ):
        """Accept a planned handoff block state bundle only from the cryptographically verified active writer."""
        from mesh.control.ownership_epoch import publish_handoff_ready

        _why, target_epoch, block, rt, ro = self._handoff_channel(run_id, channel)
        if _why:
            return pb.BundleAck(accepted=False, reason=_why)

        auth_raw = self._extract_writer_auth_bytes(None, context)
        verified_meta: dict = {}
        err = self._dyn_verify_writer_for_block(
            run_id,
            block,
            composer_id=int(header.composer_id),
            claimed_term=int(header.term),
            payload=payload,
            channel=channel,
            auth_raw=auth_raw,
            out_verified=verified_meta,
        )
        if err:
            self._record("ownership_handoff_bundles_refused")
            self._record(f"ownership_handoff_bundles_refused_{err}")
            return pb.BundleAck(accepted=False, reason=err)

        now = time.time()
        if self.store is not None and hasattr(self.store, "put_bundle"):
            self.store.put_bundle(
                run_id=run_id,
                channel=channel,
                version=int(header.version),
                term=int(header.term),
                payload=payload,
                checksum=blake_digest,
                published_at=now,
            )
        else:
            if not hasattr(self, "_bundles"):
                self._bundles = {}
            self._bundles[(run_id, channel)] = {
                "version": int(header.version),
                "term": int(header.term),
                "cid": "mem:" + blake_digest,
                "checksum": blake_digest,
                "nbytes": len(payload),
                "published_at": now,
                "payload": payload,
            }
        sha_digest = hashlib.sha256(payload).digest()
        publish_handoff_ready(
            rt.store,
            run_id,
            target_epoch=target_epoch,
            block=block,
            donor_composer_id=int(header.composer_id),
            donor_term=int(header.term),
            state_digest=sha_digest,
            nbytes=len(payload),
            step=int(header.version),
            donor_pid=str(verified_meta.get("participant_id", "")),
            donor_inc=int(verified_meta.get("incarnation", 0)),
        )
        self._record("ownership_handoff_bundles_accepted")
        return pb.BundleAck(accepted=True, version=int(header.version), term=int(header.term))

    def _dyn_ownership_key_owner(
        self, run_id: str, wire_key: str, *, force_refresh: bool = False
    ) -> int | None:
        """Return active owner composer_id for ``wire_key`` under DynRelay (-1 if FROZEN/refused, None if N/A)."""
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return None
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if not dynamic_ownership_epochs_enabled(ro):
            return None
        geom = ro.get("geometry")
        if not isinstance(geom, dict):
            return -1
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if match is None:
            return -1
        layer_idx = int(match.group(1))
        expert_id = int(match.group(2))
        layers = int(geom.get("layers", 0) or 0)
        experts = int(geom.get("experts", 0) or 0)
        total_blocks = int(geom.get("B", 0) or 0)
        if not (0 <= layer_idx < layers and 0 <= expert_id < experts and total_blocks > 0):
            return -1
        block = (layer_idx * experts + expert_id) % total_blocks
        err, active_ep, _chain, _rev, _head_seq = self._dyn_resolve_epoch_at_store_rev(
            run_id, use_read_cache=(not force_refresh)
        )
        if err or active_ep is None:
            # Fail closed: NEVER fall back to genesis owners when epochs are sealed.
            return -1
        entry = active_ep.block_entry(block)
        if entry["state"] != "ACTIVE":
            return -1
        return int(entry["writer_composer_id"])

    def _dyn_ownership_block_term(
        self, run_id: str, wire_key: str, *, composer_id: int | None = None, force_refresh: bool = False
    ) -> tuple[str, int | None]:
        """Resolve dynamic block ownership (err, term) from verified epoch or legacy etcd own/<block>.

        When ownership epochs are sealed in RunObject, fails closed on any missing or
        unverifiable epoch — NEVER falling back to ``own/<block>`` or genesis owners.
        """
        rt, ro = self._dyn_relay_runtime_for_run(run_id)
        if rt is None or ro is None:
            return "", None
        geom = ro.get("geometry")
        if not isinstance(geom, dict):
            return "", None
        match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(wire_key))
        if match is None:
            return "malformed_wire_key", None
        layer_idx = int(match.group(1))
        expert_id = int(match.group(2))
        layers = int(geom.get("layers", 0) or 0)
        experts = int(geom.get("experts", 0) or 0)
        total_blocks = int(geom.get("B", 0) or 0)
        if not (0 <= layer_idx < layers and 0 <= expert_id < experts and total_blocks > 0):
            return "malformed_wire_key", None
        block = (layer_idx * experts + expert_id) % total_blocks

        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if dynamic_ownership_epochs_enabled(ro):
            err, active_ep, _chain, _rev, _head_seq = self._dyn_resolve_epoch_at_store_rev(
                run_id, use_read_cache=False
            )
            if err or active_ep is None:
                return err or "epoch_verification_failed", None
            entry = active_ep.block_entry(block)
            if entry["state"] != "ACTIVE":
                return "not_key_holder", None
            if composer_id is not None and int(composer_id) != int(entry["writer_composer_id"]):
                return "not_key_holder", None
            return "", int(entry["term"])

        # Non-epoch (base 589306942) legacy_home path: read own/<block> unchanged.
        cache = getattr(self, "_dyn_own_term_cache", None)
        if cache is None:
            cache = self._dyn_own_term_cache = {}
        now = time.monotonic()
        cached = cache.get((run_id, block))
        if not force_refresh and cached is not None and (now - cached[0]) < 2.0:
            return cached[1], cached[2]
        try:
            from mesh.control import schema as _S
            from mesh.discovery.records import OWN as _OWN

            part = _S.Partition(str(run_id), "ownership")
            row, _rev = rt.store.get(part.key(f"own/{block}"))
            if row is None:
                from mesh.control import open_admission as _OA

                if (
                    _OA.is_enabled(ro)
                    and not _S.is_production_run(ro)
                    and not ro.get("ownership_epochs")
                    and os.environ.get("MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK", "0").strip().lower()
                    in ("1", "true", "yes", "on")
                ):
                    # Zero-pre-sealed open-admission run before dynamic block ownership
                    # (the own lane) populates own/<block>: defer to identity-era per-key fence
                    # (writer_term == 0 + physical_owner == composer_id).
                    return "", None
                return "not_key_holder", None
            own = _OWN.decode(row.value)
            if own.get("state") != "ACTIVE":
                res = ("not_key_holder", None)
            else:
                res = ("", int(own["term"]))
            cache[(run_id, block)] = (now, res[0], res[1])
            return res
        except Exception:  # noqa: BLE001
            logger.exception(
                "dyn ownership block term lookup failed for %s block %d",
                run_id,
                block,
            )
            return "assignment_unparseable", None

    def _keyframe_put_fence(
        self,
        run_id: str,
        composer_id: int,
        fields: dict,
        *,
        payload: bytes | None = None,
        auth_raw: bytes | None = None,
        channel: str = "evl-state",
        out_verified: dict | None = None,
    ) -> str:
        """'' = admitted; else the refusal reason (Review review #3).

        Under dynamic ownership epochs (sealed RunObject parameter), verifies the
        caller's Ed25519 SignedWriterAuth, payload digest, admission record,
        block fence, and current revision-bound epoch (with effective_head_seq).
        """
        holders = self._holder_composers(run_id)
        if holders is not None and int(composer_id) not in holders:
            return "ownership_fenced"
        pfenced = self._pending_fenced_composers(run_id)
        if pfenced and int(composer_id) in pfenced:
            return "ownership_fenced_pending"
        try:
            if int(composer_id) in self.store.load_retired_members(run_id):
                return "retired_composer"
        except Exception:  # noqa: BLE001 - fence must not crash the RPC
            pass
        claimed_term = int(fields["writer_term"])
        active, _pending = self.store.load_assignments(run_id)
        if not active:
            rt, ro = self._dyn_relay_runtime_for_run(run_id)
            if rt is not None and ro is not None:
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

                if dynamic_ownership_epochs_enabled(ro):
                    geom = ro.get("geometry")
                    if not isinstance(geom, dict):
                        return "assignment_unparseable"
                    match = re.fullmatch(r"moe(\d+)\.expert(\d+)", str(fields["wire_key"]))
                    if match is None:
                        return "malformed_wire_key"
                    layer_idx = int(match.group(1))
                    expert_id = int(match.group(2))
                    layers = int(geom.get("layers", 0) or 0)
                    experts = int(geom.get("experts", 0) or 0)
                    total_blocks = int(geom.get("B", 0) or 0)
                    if not (0 <= layer_idx < layers and 0 <= expert_id < experts and total_blocks > 0):
                        return "malformed_wire_key"
                    block = (layer_idx * experts + expert_id) % total_blocks
                    ver_err = self._dyn_verify_writer_for_block(
                        run_id,
                        block,
                        composer_id=int(composer_id),
                        claimed_term=claimed_term,
                        payload=b"" if payload is None else payload,
                        channel=channel,
                        auth_raw=auth_raw,
                        out_verified=out_verified,
                    )
                    if ver_err != "__DISABLED__":
                        return ver_err

            dyn_err, dyn_term = self._dyn_ownership_block_term(
                run_id, str(fields["wire_key"]), composer_id=int(composer_id)
            )
            if dyn_err:
                return dyn_err
            if dyn_term is not None:
                if claimed_term > dyn_term:
                    return "term_above_slot"
                if claimed_term < dyn_term:
                    return "term_below_slot"
                return ""
            # Identity era: terms only exist post-promotion.
            return "" if claimed_term == 0 else "term_above_slot"
        try:
            import json as _json

            from mesh.runtime.owner_assignment import OwnerAssignment

            record = OwnerAssignment.from_json_dict(_json.loads(active))
            match = re.fullmatch(
                r"moe\d+\.expert(\d+)", str(fields["wire_key"])
            )
            if match is None:
                return "malformed_wire_key"
            slot = int(match.group(1)) % int(record.owner_modulus)
            if int(composer_id) != int(record.holder_of(slot)):
                return "not_key_holder"
            slot_term = int(record.term_of(slot))
            if claimed_term > slot_term:
                return "term_above_slot"
            if claimed_term < slot_term:
                return "term_below_slot"
        except Exception:  # noqa: BLE001
            logger.exception("keyframe put fence parse failed for %s", run_id)
            return "assignment_unparseable"
        return ""

    def _require_head_store(self, context):
        if self.store is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "keyframe_heads_require_store: relay runs without a "
                "durable store",
            )

    def _require_keyframe_heads_enabled(self, context):
        """Review final review B16a: the hydration head surface is gated
        by the SAME env as passive capture and GC rooting. With the flag
        off, Put could mint durable head rows whose blobs the flag-gated
        GC rooting (store._collect_blobs) would later collect out from
        under them -- so the whole RPC surface refuses UNAVAILABLE until
        the hydration lane's own qualification flips the flag."""
        if os.environ.get("MESH_BACKBONE_KEYFRAME_HEADS", "0") != "1":
            self._record("keyframe_head_rpc_disabled")
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                "keyframe_heads_disabled: relay runs with "
                "MESH_BACKBONE_KEYFRAME_HEADS off",
            )

    @_gen_gated
    def PutKeyframeHead(self, request, context):
        """Owner refresh lane: ONE copy of a keyframe straight to the head
        store -- no mailbox rows, no C-way fan-out. All metadata is lifted
        from the frame itself (single source of truth); admission is the
        ownership fence (holder + pending + retired + per-key term cap,
        the same sets the Deliver state fence uses) and then the store's
        (epoch, term, version)-monotonic law, so a zombie old owner's
        publish is refused with the standing head in the ack. An exact
        retry of a stored head acks accepted with duplicate=true."""
        from mesh.runtime.backbone.store import (
            keyframe_head_fields_from_frame,
        )

        self._run(request.run_id)
        self._require_keyframe_heads_enabled(context)
        self._require_head_store(context)
        frame = bytes(request.payload)
        fields = keyframe_head_fields_from_frame(frame)
        if fields is None or fields["kind"] != "keyframe":
            self._record("keyframe_head_put_unparseable")
            return pb.KeyframeHeadAck(
                accepted=False,
                error="unparseable_or_non_keyframe_frame",
            )
        if str(fields["run_id"]) != str(request.run_id):
            self._record("keyframe_head_run_mismatches")
            return pb.KeyframeHeadAck(
                accepted=False,
                error=(
                    f"run_mismatch: frame carries {fields['run_id']!r}"
                ),
            )
        auth_raw = self._extract_writer_auth_bytes(None, context)
        fenced = self._keyframe_put_fence(
            request.run_id,
            int(request.composer_id),
            fields,
            payload=frame,
            auth_raw=auth_raw,
            channel="keyframe-head",
        )
        if fenced:
            self._record("keyframe_head_put_fenced")
            return pb.KeyframeHeadAck(accepted=False, error=fenced)
        accepted, duplicate, standing = self.store.put_keyframe_head(
            request.run_id, frame, fields, time.time()
        )
        # Idempotent retry semantics (Review review #6): an exact re-put of
        # the standing head is SUCCESS with the duplicate disposition, not
        # a refusal -- a response-lost retry must not read as superseded.
        ack = pb.KeyframeHeadAck(
            accepted=bool(accepted or duplicate),
            duplicate=bool(duplicate),
        )
        if standing is not None:
            ack.standing.CopyFrom(self._keyframe_head_item(standing))
        if not accepted and not duplicate:
            ack.error = "superseded_by_standing_head"
        return ack

    @_gen_gated
    def ListKeyframeHeads(self, request, context):
        """Metadata-only coverage listing: the joiner's (and the probe's)
        completeness check against PackGeometry.wire_keys()."""
        self._run(request.run_id)
        self._require_keyframe_heads_enabled(context)
        self._require_head_store(context)
        rows = self.store.load_keyframe_heads(
            request.run_id, list(request.wire_keys) or None
        )
        return pb.KeyframeHeadList(
            items=[self._keyframe_head_item(head) for head in rows]
        )

    @_gen_gated
    def FetchKeyframeHead(self, request, context):
        """One head's full artifact frame. Blob-verified server-side on
        read; the joiner re-verifies manifest sha + decode checksum before
        install, so a faulty hop cannot hand it a wrong tensor."""
        self._run(request.run_id)
        self._require_keyframe_heads_enabled(context)
        self._require_head_store(context)
        found = self.store.get_keyframe_head(
            request.run_id, str(request.wire_key)
        )
        # Materialize missing/stale owner heads from the verified EVL bank.
        rows = self.store.load_keyframe_heads(request.run_id, [str(request.wire_key)])
        row = rows[0] if rows else None
        minimum = None if row is None else (
            int(row["tail_epoch"]), int(row["tail_term"]), int(row["tail_version"])
        )
        stale = found is None or (minimum is not None and (
            int(found[0]["membership_epoch"]), int(found[0]["writer_term"]),
            int(found[0]["base_version"])
        ) < minimum)
        if stale:
            log = self._evl_for(request.run_id)
            if log is not None:
                with self._evl_lock:
                    if not hasattr(self, "_head_materialize_slots"):
                        self._head_materialize_slots = threading.BoundedSemaphore(2)
                if not self._head_materialize_slots.acquire(blocking=False):
                    return pb.KeyframeHeadFrame(found=False, error="materialization_busy_retry")
                try:
                    found = log.materialize_head(str(request.wire_key), minimum_order=minimum)
                finally:
                    self._head_materialize_slots.release()
        if found is None:
            return pb.KeyframeHeadFrame(found=False, error=f"no_head_for:{request.wire_key}")
        head, payload = found
        frame = pb.KeyframeHeadFrame(found=True, payload=payload)
        frame.item.CopyFrom(self._keyframe_head_item(head))
        return frame

    def Ping(self, request, context):
        """O(1) relay contract: no run scans, no state locks (B3)."""
        from mesh.runtime.fleet_generation import live_fleet_generation

        _rc_rt = self._relay_caller_runtime()
        if _rc_rt is not None:
            # Under a sealed relay policy a relay names its own peer id, so a
            # calling relay can address its signed statements to it. The
            # value is public (it is in the signed relay set).
            try:
                from . import relay_caller_auth as _rca

                context.send_initial_metadata(
                    ((_rca.PEER_ID_METADATA_KEY, bytes(_rc_rt.node.peer_id)),)
                )
            except Exception:  # noqa: BLE001
                pass

        now = time.monotonic()
        # Fleet hold flag: file-based like the generation pin (re-read
        # per Ping, mtime-cheap). Non-empty content = hold reason.
        _hold = ""
        try:
            _hold_path = os.environ.get(
                "MESH_FLEET_HOLD_FILE",
                os.path.join(
                    os.path.dirname(
                        os.environ.get(
                            "MESH_LIVE_GENERATION_FILE",
                            "/opt/parallax/backbone/live_generation",
                        )
                    ),
                    "fleet_hold",
                ),
            )
            if os.path.exists(_hold_path):
                with open(_hold_path) as _hf:
                    _hold = _hf.read().strip()[:200]
        except Exception:
            _hold = ""
        return pb.PingResponse(
            serving_uuid=self.serving_uuid,
            live_generation=live_fleet_generation() or "",
            sweep_age_s=float(now - self._last_sweep_mono),
            uptime_s=int(now - self._started_mono),
            fleet_hold=_hold,
        )

    @_gen_gated
    def ApplyAck(self, request, context):
        """Batched idempotent post-apply progress (B2, b010 expiry fix).

        Consumers report the max boundary they have APPLIED per fragment
        group, only after confirm_applied. Retention protection follows
        the MIN over contribution AND apply progress, so committed bytes
        stay fetchable until every registered participant has actually
        applied them (or been removed).
        """
        if self._public_run_sealed() and self._caller_less_lane_refusal("ApplyAck"):
            # The progress notes of the collective lane, which is closed on a public run
            # (Contribute): the call has no caller authentication and each item is a stored
            # row under a name of the caller's choosing.  (A run that is not public is as before.)
            return pb.ApplyAckResponse(accepted=False)
        state = self._run(request.run_id)
        if getattr(state, "retired", False):
            return pb.ApplyAckResponse(accepted=False)
        n = 0
        for item in request.items:
            self.store.record_apply_progress(
                request.run_id, str(item.grp), int(request.box_id),
                int(item.boundary),
            )
            n += 1
        if n:
            self._note_progress(request.run_id, int(request.box_id), "apply_ack")
        self._record("csrda_apply_acks", float(n))
        return pb.ApplyAckResponse(accepted=True)

    @_gen_gated
    def Barrier(self, request, context):
        # Where anyone can call (a public run, with or without the learner tier): the caller
        # check below needs no learner verifier (a member of the existing tier or an owner
        # host signs for the composer id it holds).
        _learners = self._anyone_can_call()
        # AUTHENTICATE FIRST where learners are served: nothing of the run's state
        # (its member table, its barrier table) is touched for a caller that has
        # not proven it holds the composer id it names.
        _caller = self._barrier_caller_check(request, context) if _learners else ""
        state = self._run(request.run_id)
        self._touch_member(state, request.composer_id)
        with state.lock:
            barrier = state.barriers.get(request.barrier_key)
            if barrier is None:
                if _learners:
                    self._barrier_admit_new(state, _caller, context)
                barrier = Barrier(barrier_key=request.barrier_key, creator=_caller)
                state.barriers[request.barrier_key] = barrier
            barrier.touched = time.monotonic()
            barrier.entries[int(request.composer_id)] = request.value
            expected = state.world_size or len(state.members)
            # Rank-0-per-node barriers encode `:expect=N` so they do not
            # wait for every registered composer (C=32 would never release).
            marker = ":expect="
            if marker in request.barrier_key:
                try:
                    expected = int(request.barrier_key.rsplit(marker, 1)[1])
                except ValueError:
                    pass
            arrived = len(barrier.entries)
            if arrived >= expected > 0:
                barrier.released.set()
        # wait_ms=0 (missing field on a fabric hop) used to return
        # immediately with arrived=1/4. Keep a small floor so siblings
        # can land on the same Barrier object.
        wait_s = max(float(request.wait_ms) / 1000.0, 15.0)
        _wait_token = None
        if _learners:
            _admitted_ms, _wait_token = self._collective_wait_admit(
                int(wait_s * 1000), self._BARRIER_MAX_WAIT_MS, context)
            wait_s = _admitted_ms / 1000.0
        deadline = time.monotonic() + wait_s
        _client_gone = self._client_gone_fn(context)
        try:
            while not barrier.released.is_set() and time.monotonic() < deadline:
                barrier.released.wait(timeout=0.05)
                if _client_gone():
                    self._record("barrier_wait_ended_client_gone")
                    break
        finally:
            if _wait_token is not None:
                self._poll_wait_exit(_wait_token)
        with state.lock:
            entries = [
                pb.BarrierEntry(composer_id=cid, value=val)
                for cid, val in sorted(barrier.entries.items())
            ]
            expected = state.world_size or len(state.members)
            marker = ":expect="
            if marker in request.barrier_key:
                try:
                    expected = int(request.barrier_key.rsplit(marker, 1)[1])
                except ValueError:
                    pass
            return pb.BarrierResponse(
                released=barrier.released.is_set(),
                arrived=len(barrier.entries),
                expected=expected,
                entries=entries,
            )

    # --------------------------------------------------------------- health --
    def Health(self, request, context):
        with self._runs_lock:
            runs = list(self._runs.values())
        open_rounds = 0
        items = 0
        nbytes = 0
        # Known lanes always report, INCLUDING zero: a backlog that just
        # drained must chart as 0, not as a gap that dashboards interpolate.
        lane_open: dict[str, int] = {
            "csrda": 0, "gather": 0, "mean": 0, "consensus_rda": 0
        }
        csrda_live: list = []
        lock_stats: dict[str, float] = {}
        for state in runs:
            with state.lock:
                for r in state.rounds.values():
                    # The byte gauge tracks RESIDENCY, so it includes every
                    # uncommitted csrda round -- a fenced round mid-commit
                    # still holds its arrays until the merge thread loses
                    # at the store and releases.
                    if r.merge == "csrda" and r.committed is None:
                        csrda_live.append(r)
                    # Fenced rounds are terminal (they can never commit and
                    # refuse folds); counting them as open made every fence
                    # look like a stuck backlog.
                    if r.committed is None and not r.fenced:
                        open_rounds += 1
                        lane_open[r.merge] = lane_open.get(r.merge, 0) + 1
                for box in state.mailboxes.values():
                    items += len(box.items)
                    nbytes += box.nbytes
            with state.lock.stats_lock:
                for key, value in state.lock.stats.items():
                    lock_stats[key] = max(lock_stats.get(key, 0.0), value)
        # Resident csrda accumulator bytes (local sums AND retained peer
        # partials -- on a committer the partials are (R-1) more fragment-
        # sized arrays per round) -- the gauge that would have shown the
        # OOM-shaped growth curves numerically instead of via `free`.
        # Summed OUTSIDE state.lock, under each round's own lock (never
        # nested), so a concurrent release cannot race the reads.
        csrda_accum_bytes = 0
        for rnd in csrda_live:
            with rnd.lock:
                csrda_accum_bytes += rnd.local.accumulator_bytes()
                for peer in rnd.peer_partials.values():
                    peer_bytes = getattr(peer, "accumulator_bytes", None)
                    if callable(peer_bytes):
                        csrda_accum_bytes += peer_bytes()
        with self._metrics_lock:
            metrics = dict(self._metrics)
        metrics.update(self._evl_outbox_gauges())
        metrics.update(self._evl_slot_gauges())
        # Store-size alarm (atlas-h): the durable store's own gauges --
        # `store_bytes`, `csrda_round_bytes`, `csrda_store_over_budget`,
        # `csrda_rounds_evicted_budget`, `csrda_budget_evicted_young` --
        # were previously visible only in relay logs; the flood was
        # diagnosed via `df`. Surface them through Health so per-relay
        # dashboards chart and alarm on them like any other lane metric.
        # setdefault, never overwrite: a handful of names exist in BOTH
        # maps with different counting paths (e.g. `rounds_fenced`), and a
        # silent clobber would change a published metric's meaning.
        if self.store is not None:
            for name, value in dict(self.store.metrics).items():
                metrics.setdefault(name, float(value))
        metrics["csrda_accum_bytes"] = float(csrda_accum_bytes)
        # WP5 (2026-09-14): the syncer's per-version outer-step stats (consensus, RDA
        # amplification, momentum/fresh, gate cosine, mu_eff, norms, caps) as
        # ``outer.<cls>.<key>`` medians across the fragments' latest committed versions,
        # read from the trunk record store (memoised per (run, fragment, version)).
        if self.store is not None:
            try:
                from mesh.runtime.lane_telemetry import outer_step_health_metrics

                cache = getattr(self, "_outer_health_cache", None)
                if cache is None:
                    cache = self._outer_health_cache = {}
                metrics.update(outer_step_health_metrics(
                    self.store, [str(state.run_id) for state in runs], cache=cache))
            except Exception:  # noqa: BLE001 - Health must always answer
                pass
        # Per-lane open-round counters: aggregate open_rounds hid which lane
        # was piling up (a csrda backlog and a gather backlog need opposite
        # responses).
        for lane, count in lane_open.items():
            metrics[f"open_rounds_{lane}"] = float(count)
        # Lock contention is part of health: the 2026-08-04 freeze produced
        # ZERO errors anywhere -- the only honest signal was how long the run
        # lock was being held, and nothing reported it.
        metrics.update(lock_stats)
        metrics.update(_said_hooks.relay_said_flat(self))
        home = getattr(self, "_trunk_home", None)
        if home is not None:
            # Per-home round periods for the ACTIVE runs, recomputed at most every 30 s from
            # the store's write-time stamp cache (review I5: Health sits on the csrda pre-fence
            # handshake, the box connect path and the dash poll; it must never scan rows).
            cache = getattr(self, "_trunk_period_cache", None)
            now_s = time.monotonic()
            if cache is None or now_s >= cache[0]:
                period_metrics = {}
                for state in runs:
                    run_id = str(state.run_id)
                    try:
                        periods = home.home_round_periods(run_id)
                    except Exception:  # noqa: BLE001 - Health must always answer
                        continue
                    for relay, period in periods.items():
                        for key, value in period.items():
                            period_metrics[f"trunk_home_period.{run_id}.{relay}.{key}"] = float(value)
                cache = self._trunk_period_cache = (now_s + 30.0, period_metrics)
            metrics.update(cache[1])
        # Exact u64 digest over two float-exact 32-bit halves: the metrics
        # map is double-valued and cannot carry a u64 directly. Clients
        # verify their home relay's digest BEFORE any fence (§3.3).
        metrics["csrda_topology_digest_hi"] = float(self._topology_digest >> 32)
        metrics["csrda_topology_digest_lo"] = float(
            self._topology_digest & 0xFFFFFFFF
        )
        return pb.HealthResponse(
            healthy=getattr(self, "_listener_ready", True),
            region=self.region,
            open_rounds=open_rounds,
            mailbox_items=items,
            mailbox_bytes=nbytes,
            connected_peers=len(self.peers),
            metrics=metrics,
        )

    # -------------------------------------------------------------- sweeper --
    def _sweep_loop(self) -> None:
        """Close rounds whose deadline passed so no client waits forever."""
        while not self._stop.wait(0.25):
            # B3 relay-contract heartbeat: stamped at iteration TOP so a
            # sweep wedged mid-body still ages out visibly via Ping.
            self._last_sweep_mono = time.monotonic()
            try:
                # Expired durable-load share entries must not wait for the
                # next fetch to be reclaimed -- fetches may simply stop.
                # BEFORE the due-round commits: those run synchronously and
                # a fat merge would otherwise hold expired blobs for its
                # full duration on top of its own transient.
                with self._csrda_pull_lock:
                    self._purge_csrda_load_cache_locked()
                self._prune_csrda_admission()
                self._drop_foreign_generation_runs()
                with self._runs_lock:
                    runs = list(self._runs.values())
                for state in runs:
                    with state.lock:
                        # Fix C: due at the ACCEPT clock (accept <= commit
                        # always). _maybe_ship_partial closes/ships the
                        # region at accept; _try_commit itself gates on the
                        # COMMIT clock (rnd.deadline), so between the two
                        # the round merges any partials still in flight
                        # and commits -- with whoever contributed -- at
                        # commit_deadline. That bound is the anti-gridlock
                        # invariant: no round outlives epoch + commit.
                        due = [
                            r
                            for r in state.rounds.values()
                            if r.committed is None
                            and time.monotonic()
                            >= (r.accept_deadline or r.deadline)
                        ]
                    for rnd in due:
                        self._maybe_ship_partial(state, rnd)
                        self._try_commit(state, rnd)
                    self._evict_committed_rounds(state)
                    self._expire_mailbox_items(state)
                    self._age_out_members(state)
                    self._retire_dead_composer_mailboxes(state)
                    self._eager_prefetch_csrda(state)
                if self.rap is not None:
                    # Deadline-close RAP windows (windows close at DEADLINE,
                    # never early -- the sweeper is the only clock they need).
                    self.rap.tick()
                # Trunk chain rounds close at their deadline, never early
                # (trunk_chain.py: a close is a root transition).
                with self._trunk_lock:
                    chains = list(self._trunk_chains.values())
                for chain in chains:
                    try:
                        chain.close_due_rounds()
                    except Exception:  # noqa: BLE001 - one chain, one log line
                        logger.exception(
                            "trunk chain close failed run=%s", chain.run_id
                        )
                if (
                    self.store is not None
                    and time.monotonic() - self._last_cleanup
                    >= self.config.cleanup_interval_s
                ):
                    self._last_cleanup = time.monotonic()
                    self.store.cleanup()
            except Exception:  # noqa: BLE001
                logger.exception("backbone sweeper iteration failed")

    def _drop_foreign_generation_runs(self) -> None:
        """Drop in-memory mailbox/members for a generation that is not live.

        ae36 zombie JOINs from ab12/ad06 sat on relay_d's membership
        topic; recovered mail from a prior gen (aa15 ~100k rows) made
        Poll hex-encode stale evidence. Register already NACKs a JOIN
        whose run_id does not contain MESH_FLEET_GENERATION. This sweep
        is the matching GC so those runs cannot occupy RAM or Poll.
        """
        from mesh.runtime.fleet_generation import (
            live_fleet_generation,
            run_id_matches_generation,
        )

        live = live_fleet_generation()
        _only = self._only_run_served()
        if _only:
            # A relay of a sealed public run serves that run alone (_run refuses any other).
            # A run state of another id can only predate the moment the sealed run object was
            # attached (rows recovered at start, a call taken before the attach): it is dropped
            # from memory here.  Its stored rows stay in the store and are not read again while
            # this relay serves the sealed run (only rows of a stale generation are purged,
            # below, as before).
            with self._runs_lock:
                _foreign = [
                    rid for rid in self._runs
                    if rid != _only and (not live or run_id_matches_generation(rid, live))
                ]
                for rid in _foreign:
                    _st = self._runs.pop(rid, None)
                    if _st is not None:
                        _st.retired = True
            if _foreign:
                self._record("foreign_runs_dropped", float(len(_foreign)))
        if not live:
            return
        with self._runs_lock:
            stale = [
                rid for rid in self._runs
                if not run_id_matches_generation(rid, live)
            ]
            popped = []
            for rid in stale:
                state = self._runs.pop(rid, None)
                if state is None:
                    continue
                # Retire the detached object: an RPC that captured this
                # state pre-drop must not mutate/persist/succeed on it.
                state.retired = True
                popped.append(rid)
        if not popped:
            return
        # Mailbox/member counting and logging happen OUTSIDE _runs_lock,
        # on retired objects, aggregated to ONE line (the b010 4Hz
        # per-run WARNING stream was a wedge ingredient).
        logger.warning(
            "dropped %d stale-generation run(s) (live=%s): %s",
            len(popped), live, ",".join(popped[:8]),
        )
        self._record("stale_generation_runs_dropped", float(len(popped)))
        # Purge durable rows so restarts cannot rehydrate them.
        for rid in popped:
            try:
                log = None
                evl = getattr(self, "_evl", None)
                if evl is not None:
                    log = evl.pop(rid, None)
                if log is not None:
                    try:
                        log.close()  # quiesce: no applier re-inserts rows mid-purge
                    except Exception:  # noqa: BLE001
                        logger.exception("EVL close before purge failed for %s", rid)
                self.store.purge_run(rid)
            except Exception:
                logger.exception("stale-run store purge failed for %s", rid)

    def _eager_prefetch_csrda(self, state: RunState) -> None:
        """EAGER cross-relay result replication (v37, topology ruling: the
        two-relay redundancy STAYS — the user vetoed single-relay as
        fragile — so the hop tax goes instead). Before this, a committed
        csrda result crossed regions only on DEMAND (_pull_committed_csrda
        under a waiting client fetch): every non-committer-region box paid
        the hop inside its fetch chain, and the lone relay_c-homed box paid
        it most. Now the sweeper prefetches: any open csrda round we hold a
        local shell for (we received contributions and shipped a partial)
        whose committer is our PEER and whose deadline has passed gets
        pulled in the background — by the time clients fetch, it is a
        local-store hit. Reuses the single-flight pull (concurrent client
        demand coalesces); capped per pass to bound bandwidth spikes; store
        idempotency makes double-arrival a no-op."""
        if self.store is None:
            return
        with state.lock:
            candidates = [
                r.round_key
                for r in state.rounds.values()
                if r.round_key.startswith("csrda")
                and r.committed is None
                and not r.fenced
                and time.monotonic() >= r.deadline
                and not self._is_committer(r.round_key)
            ]
        pacing = getattr(self, "_eager_prefetch_next_try", None)
        if pacing is None:
            pacing = {}
            self._eager_prefetch_next_try = pacing
        if len(pacing) > 4096:
            pacing.clear()
        now = time.monotonic()
        pulled = 0
        for round_key in candidates:
            if pulled >= 8:
                break
            pace_key = (state.run_id, round_key)
            if now < pacing.get(pace_key, 0.0):
                continue
            try:
                if self._pull_committed_csrda(
                    state, round_key, self.committer_for(round_key)
                ):
                    pulled += 1
                    pacing.pop(pace_key, None)
                    self._record("csrda_eager_prefetched")
                else:
                    # Not committed on the peer yet (or another fetcher
                    # holds the flight): back off — the sweeper runs at
                    # 4 Hz and must never hammer the committer per round.
                    pacing[pace_key] = now + 5.0
            except Exception:  # noqa: BLE001
                # Peer unreachable: the demand-time pull and the client
                # fetch chain remain the fallback — prefetch is an
                # accelerator, never a correctness gate.
                pacing[pace_key] = now + 15.0
                self._record("csrda_eager_prefetch_failed")

    def _retire_dead_composer_mailboxes(self, state: RunState) -> None:
        """Drop non-keyframe rows of composers silent past the dead horizon.

        Liveness is ``Member.last_seen`` (see ``_mailbox_retired_ack_error``),
        never poll cadence: a slow-but-still-Registering/Polling composer
        is untouched. Topic (pubsub) mailboxes are not composers. Rows of
        kind ``state_keyframe`` stay -- they are the repair the owner
        needs if it comes back. ``MESH_BACKBONE_DEAD_COMPOSER_S=0`` is
        the kill switch. Uses ``delete_mail_many`` so store.py stays
        unchanged.
        """
        horizon = _dead_composer_s()
        if horizon <= 0:
            return
        now = time.monotonic()
        dead: list[int] = []
        with state.lock:
            for cid, member in state.members.items():
                dest = int(cid)
                if dest >= _TOPIC_SLOT_BASE or dest in (
                    _FANOUT_ALL_SLOT, _EVL_PUBLISH_SLOT,
                ):
                    continue
                if (now - float(member.last_seen)) >= horizon:
                    dead.append(dest)
        if not dead:
            return
        swept_rows = 0
        swept_bytes = 0
        swept_cids: list[int] = []
        for dest in dead:
            with state.lock:
                box = state.mailboxes.get(dest)
            if box is None:
                continue
            dropped: list[int] = []
            freed = 0
            with box.arrival:
                for seq, item in list(box.items.items()):
                    kind = str(
                        getattr(getattr(item, "header", None), "kind", "")
                        or ""
                    )
                    if kind == "state_keyframe":
                        continue
                    box.items.pop(seq, None)
                    nbytes = len(item.payload)
                    box.nbytes -= nbytes
                    freed += nbytes
                    dropped.append(int(seq))
                if dropped:
                    if box.nbytes < 0:
                        box.nbytes = 0
                    box.arrival.notify_all()
            if not dropped:
                continue
            swept_rows += len(dropped)
            swept_bytes += freed
            swept_cids.append(dest)
            if self.store is not None and state.run_id:
                try:
                    self.store.delete_mail_many(
                        run_id=state.run_id,
                        composer_id=dest,
                        sequences=dropped,
                    )
                except Exception:
                    logger.exception(
                        "dead-composer mailbox sweep could not drop "
                        "durable rows %s/%s",
                        state.run_id, dest,
                    )
        if swept_rows:
            self._record("mailbox_dead_swept_rows", float(swept_rows))
            self._record("mailbox_dead_swept_bytes", float(swept_bytes))
            ids = (
                swept_cids if len(swept_cids) <= 16
                else f"{swept_cids[:16]}...+{len(swept_cids) - 16}"
            )
            logger.warning(
                "run %s: dead-composer mailbox sweep: swept_rows=%d "
                "swept_bytes=%d composers=%d horizon=%.0fs ids=%s",
                state.run_id, swept_rows, swept_bytes, len(swept_cids),
                horizon, ids,
            )

    def _expire_mailbox_items(self, state: RunState) -> None:
        """Age-based mailbox eviction: queues must self-clear.

        The item/byte budgets bound SIZE but let a dead consumer's mail sit
        forever below the caps, and the durable store's TTL sweep only
        covers rows that reached disk. Expire in-memory items older than
        mailbox_ttl_s so a run whose consumer never returns converges to
        empty instead of pinning stale generations (2026-08-20: two weeks
        of same-run-id C16 generations left full 8192-item mailboxes aged
        12h+ on relay_d; the live generation's mail drowned behind them).
        """
        ttl = float(self.config.mailbox_ttl_s)
        if ttl <= 0:
            return
        now = time.monotonic()
        expired = 0
        freed = 0
        doomed: list[tuple[int, list[int]]] = []
        with state.lock:
            for box in state.mailboxes.values():
                dropped = []
                while box.items:
                    seq, item = next(iter(box.items.items()))
                    if now - item.stored_at < ttl:
                        break
                    box.items.popitem(last=False)
                    box.nbytes -= len(item.payload)
                    freed += len(item.payload)
                    dropped.append(int(seq))
                if dropped:
                    expired += len(dropped)
                    doomed.append((int(box.composer_id), dropped))
        # Durable twins OUTSIDE state.lock, one transaction per 500 rows
        # (b134 relay_d: one sqlite round-trip per row under the run lock
        # stalled Health and every other RPC for seconds). The RAM items
        # are already gone, so a Poll cannot serve them, and their sequences
        # are below every live allocation, so no new row can collide. A
        # crash before the delete leaves the rows on disk, as a crash
        # between the RAM pop and the per-row delete always could.
        if self.store is not None and state.run_id:
            for composer_id, dropped in doomed:
                try:
                    self.store.delete_mail_many(
                        run_id=state.run_id,
                        composer_id=composer_id,
                        sequences=dropped,
                    )
                except Exception:
                    logger.exception(
                        "mailbox TTL evict could not drop %d durable row(s) "
                        "%s/%s",
                        len(dropped), state.run_id, composer_id,
                    )
        if expired:
            self._record("mailbox_ttl_expired", float(expired))
            self._record("mailbox_ttl_bytes_expired", float(freed))
            logger.warning(
                "run %s: expired %d mailbox item(s) / %d bytes older than "
                "%.0fs from RAM -- their consumers never came back",
                state.run_id, expired, freed, ttl,
            )

    def _evict_committed_rounds(self, state: RunState) -> None:
        """RAM discipline for terminal rounds. Three lanes of discipline:

        csrda (section 4): evict the whole round from memory after
        RESULT_RAM_TTL (and beyond a count cap), retiring the key. The
        retired-key tombstone IS the terminal flag -- late contributions and
        partials get "round already committed" -- and the durable store
        (mandatory for this lane) keeps serving fetchers. Blob eviction can
        therefore never reopen a round.

        Every other committed round, when its bytes are DURABLE here
        (rnd.durable): same TTL, plus a BYTE budget over the retained
        committed payloads, oldest first. The count cap
        (max_rounds_retained) was sized for metadata rounds and is byte
        blind: a gdn2c gather round carries a ~participants x fragment wire
        (406 MB at C32), one committed every ~70 s, and the count cap alone
        let the 2026-08-09 relay_d relay grow ~36 GB/h to a 130 GB OOM while
        the durable store held 4 GB. Serving keeps working after eviction
        via FetchResult's store fallthrough; non-durable rounds (storeless
        relay, or a pull whose persist failed) are never byte/TTL evicted --
        the count cap remains their only, pre-existing, bound.

        Uncommitted rounds long past ANY legitimate commit horizon
        (deadline + round_ttl_s): evicted and retired. Deadline chains
        across relays are bounded by a few round_deadline_s, so an
        uncommitted round an entire round_ttl_s past its own deadline can
        never commit -- but a non-committer's copy still pins every local
        contribution payload it accumulated (its committer may simply never
        have been asked for the result here)."""
        now = time.monotonic()
        with state.lock:
            committed = [
                (key, rnd)
                for key, rnd in state.rounds.items()
                if rnd.merge == "csrda" and rnd.committed is not None
            ]
            evict = [
                key
                for key, rnd in committed
                if now - rnd.created_at >= self.config.csrda_result_ram_ttl_s
            ]
            overflow = len(committed) - len(evict) - int(
                self.config.csrda_result_ram_max
            )
            if overflow > 0:
                survivors = [
                    (key, rnd) for key, rnd in committed if key not in set(evict)
                ]
                survivors.sort(key=lambda item: item[1].created_at)
                evict.extend(key for key, _ in survivors[:overflow])
            csrda_evicted = len(evict)
            # ---- general lanes: TTL + byte budget over durable results ----
            general = [
                (key, rnd)
                for key, rnd in state.rounds.items()
                if rnd.merge != "csrda"
                and rnd.committed is not None
                and rnd.durable
            ]
            ttl = self.config.result_ram_ttl_s
            expired = [
                key
                for key, rnd in general
                if now - (rnd.committed_ts or rnd.created_at) >= ttl
            ]
            evict.extend(expired)
            expired_set = set(expired)
            survivors = [
                (key, rnd) for key, rnd in general if key not in expired_set
            ]
            retained = sum(len(rnd.committed) for _key, rnd in survivors)
            budget = int(self.config.round_ram_bytes)
            # state.rounds is insertion-ordered, so survivors are already
            # oldest first.
            for key, rnd in survivors:
                if retained <= budget:
                    break
                retained -= len(rnd.committed)
                evict.append(key)
            # ---- stale uncommitted rounds: reclaim and retire -------------
            stale_after = self.config.round_ttl_s
            stale = [
                key
                for key, rnd in state.rounds.items()
                if rnd.committed is None
                and not rnd.committing
                and now >= rnd.deadline + stale_after
            ]
            evict.extend(stale)
            stale_set = set(stale)
            reclaimed_uncommitted = 0
            first_reclaimed = None
            gap_committed_csrda = 0
            gap_committed_general = 0
            for key in evict:
                popped = state.rounds.pop(key, None)
                if popped is None:
                    continue
                # EVERY state check runs under the round's lock (same
                # discipline as _evict_rounds): a mid-commit round is not
                # evictable at all -- its store-linearized publication
                # ignores fences -- and a round that COMMITTED in the
                # pop-to-lock gap without durability holds the ONLY copy of
                # its bytes (non-durable rounds are exempt from TTL
                # eviction by contract; the count cap is their only bound).
                # Both re-map and are NOT retired. An idle uncommitted
                # round is fenced so a captured reference can neither fold
                # nor start a commit. rnd.lock nests inside the caller-held
                # state.lock, the canonical order.
                remap = False
                gap_commit = False
                with popped.lock:
                    if popped.committed is None and popped.committing:
                        remap = True
                    elif popped.committed is not None and not popped.durable:
                        remap = True
                    elif popped.committed is None:
                        popped.fenced = True
                        if popped.merge == "csrda":
                            popped.local.release_arrays()
                        else:
                            popped.local.release_payloads()
                        popped.peer_partials.clear()
                        reclaimed_uncommitted += 1
                        if first_reclaimed is None:
                            first_reclaimed = key
                    elif key in stale_set:
                        # Durable commit that landed in the gap: a genuine
                        # result eviction, counted with its lane below.
                        gap_commit = True
                if remap:
                    state.rounds[key] = popped
                    continue
                if gap_commit:
                    if popped.merge == "csrda":
                        gap_committed_csrda += 1
                    else:
                        gap_committed_general += 1
                if popped.committed is not None:
                    # gen-20: eviction-time durable marker for committed
                    # gdn2c rounds (no-op when the real bytes are stored).
                    self._ensure_evicted_gdn2c_marker(state, key, popped)
                state.retired_round_keys[key] = True
                while len(state.retired_round_keys) > 65536:
                    state.retired_round_keys.popitem(last=False)
        if csrda_evicted + gap_committed_csrda:
            self._record(
                "csrda_results_ram_evicted",
                float(csrda_evicted + gap_committed_csrda),
            )
        if len(evict) - len(stale) - csrda_evicted + gap_committed_general > 0:
            self._record(
                "results_ram_evicted",
                float(
                    len(evict) - len(stale) - csrda_evicted
                    + gap_committed_general
                ),
            )
        if reclaimed_uncommitted:
            self._record(
                "stale_rounds_ram_evicted", float(reclaimed_uncommitted)
            )
            logger.warning(
                "reclaimed %d uncommitted round(s) more than %.0fs past "
                "their deadline (first: %s)",
                reclaimed_uncommitted, stale_after, first_reclaimed,
            )

    def _evict_rounds(self, state: RunState) -> None:
        limit = self.config.max_rounds_retained
        # Mid-commit rounds are NOT evictable: their merge already holds the
        # arrays outside the lock and its store-linearized publication would
        # proceed regardless of any fence flag -- retiring one would leave a
        # detached object that still commits. They are skipped this pass
        # (re-inserted below, oldest-first preserved) and become ordinary
        # committed rounds -- or failed ones -- within one merge.
        skipped: list = []
        while len(state.rounds) > limit:
            key, rnd = state.rounds.popitem(last=False)
            # EVERY state check runs under rnd.lock -- checking `committed`
            # outside it let a commit finish in the pop-to-lock gap and be
            # mis-handled as an uncommitted reclaim. Exactly one of three
            # states holds under the lock: committed (ordinary eviction),
            # mid-commit (not evictable -- its store-linearized publication
            # ignores fences; skip and re-map), or idle-uncommitted (fence
            # the detached object so a captured reference can neither fold
            # nor start a commit, then release). Caller holds state.lock;
            # rnd.lock nests inside it in that order everywhere.
            with rnd.lock:
                if rnd.committed is None and rnd.committing:
                    skipped.append((key, rnd))
                    continue
                uncommitted = rnd.committed is None
                if uncommitted:
                    rnd.fenced = True
                    if rnd.merge == "csrda":
                        rnd.local.release_arrays()
                    else:
                        rnd.local.release_payloads()
                    rnd.peer_partials.clear()
            if uncommitted:
                self._record("rounds_evicted_uncommitted")
                logger.warning(
                    "evicting uncommitted round %s (age %.0fs) -- retention "
                    "limit %d reached",
                    key, time.monotonic() - rnd.created_at, limit,
                )
            else:
                self._record("rounds_evicted")
                # gen-20: a committed gdn2c eviction leaves a durable
                # consumable row (no-op when the real bytes are stored).
                self._ensure_evicted_gdn2c_marker(state, key, rnd)
            # Tombstone the key: whether this round committed (peers may
            # have applied its bytes) or expired uncommitted (peers may have
            # classified it as missed), recreating it later would let a
            # straggler commit a second result under the same identity.
            state.retired_round_keys[key] = True
            while len(state.retired_round_keys) > 65536:
                state.retired_round_keys.popitem(last=False)
        # Mid-commit skips can leave the map at limit + skipped for one
        # merge's duration -- inherent, since those rounds cannot be evicted
        # at all; the next call retries them once their merges resolve.
        for key, rnd in reversed(skipped):
            state.rounds[key] = rnd
            state.rounds.move_to_end(key, last=False)

    def shutdown(self) -> None:
        self._stop.set()
        _worker_sup = getattr(self, "_relay_worker_supervisor", None)
        if _worker_sup is not None:  # sealed relay_tier_policy.worker_processes only
            _worker_sup.stop()
        # EVL first: the anti-entropy thread and the logs touch the store,
        # so both go quiet before the store closes below.
        _evl_wake = getattr(self, "_evl_wake", None)
        if _evl_wake is not None:
            _evl_wake.set()
        _evl_thread = getattr(self, "_evl_thread", None)
        if _evl_thread is not None and _evl_thread.is_alive():
            # Short join: a pull blocked inside a peer RPC deadline must
            # not hold shutdown; the thread is a daemon and checks _stop
            # at every step boundary.
            _evl_thread.join(timeout=5.0)
        # Forward senders too (a catch-up build reads the logs below).
        for outbox in list(getattr(self, "_evl_outboxes", {}).values()):
            outbox.stop(timeout=0.2)
        _evl_lock = getattr(self, "_evl_lock", None)
        if _evl_lock is not None:
            with _evl_lock:
                logs = list(self._evl.values())
                self._evl.clear()
            for log in logs:
                try:
                    log.close()
                except Exception:  # noqa: BLE001 - shutdown never raises
                    logger.exception("expert version log close failed")
        _home = getattr(self, "_trunk_home", None)
        if _home is not None:
            try:
                _home.close()
            except Exception:  # noqa: BLE001 - shutdown never raises
                logger.exception("trunk home close failed")
        _sweeper = getattr(self, "_sweeper", None)
        if _sweeper is not None and _sweeper.is_alive():
            # Join BEFORE closing the store: the sweeper does real work on
            # leftover rounds and a store closed under it hangs test
            # teardowns (the horizon-fence suite's exclusion cause). 30 s
            # because one peer pull inside a sweep can legitimately block
            # for a large fraction of its RPC deadline.
            _sweeper.join(timeout=30.0)
        if _sweeper is not None and _sweeper.is_alive():
            # SQLite closed under a live sweeper is a use-after-close;
            # leaking the handle for the last seconds of process life is
            # the safe side (code-review r1, Review #9).
            logger.warning(
                "backbone shutdown: sweeper still alive after 30s join; "
                "leaving store open"
            )
        elif self.store is not None:
            dispatcher = getattr(self, "dyn_dispatcher", None)
            if dispatcher is None:
                self.store.close()
            else:
                dispatcher.close_store_when_idle(self.store)
        with self._peer_lock:
            for channel in self._peer_channels.values():
                channel.close()
            self._peer_channels.clear()
            for channel in self._peer_lane_channels.values():
                channel.close()
            self._peer_lane_channels.clear()


@dataclass
class BackboneConfig:
    region: str = os.environ.get("MESH_BACKBONE_REGION", "local")
    self_endpoint: str = os.environ.get("MESH_BACKBONE_SELF", "127.0.0.1:9500")
    peers: tuple = ()
    port: int = int(os.environ.get("MESH_BACKBONE_PORT", "9500"))
    # Sized for PARKED threads, not CPU. FetchResult holds a worker for as
    # long as its round stays uncommitted, and an outer sync is 24 composers x
    # 8 fragments = ~192 simultaneous fetch streams. At 64 workers the pool
    # exhausted at every outer sync: Poll (supervisor heartbeats), Deliver and
    # Health queued behind parked fetchers for MINUTES, every supervisor saw
    # every peer go silent ~122s, and the fleet killed itself twice -- with
    # zero lock contention (hold max 1.7 ms) and idle CPUs. Threads blocked on
    # an Event cost ~8 MB stack each; 512 is ~4 GB worst-case on a 125 GB box.
    workers: int = int(os.environ.get("MESH_BACKBONE_WORKERS", "512"))
    round_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_ROUND_DEADLINE_S", "120")
    )
    manifest_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_MANIFEST_DEADLINE_S", "1800")
    )
    # --- csrda relay-merge lane (WSC_CSRDA_MERGE.md sections 3-4) ----------
    # Separate deadline knob: this lane's contributor spread is step-skew
    # across boxes, not intra-step jitter.
    # Gen-5 incident default: 480 = design cross-box spread at ramp
    # (scaled defer x min step ~ 422 s) + CSRP hop bound. The old "0 ->
    # fall back to the generic 120 s" default was the missing inequality
    # row that deadline-committed rounds with partial contributor sets
    # fleet-wide on the first live flight. The generic 120 s deadline
    # STAYS for every other lane (their rounds are intra-step-jitter
    # sized); csrda pays for its step-skew spread here alone.
    csrda_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_CSRDA_DEADLINE_S", "480") or 0.0
    )
    # Family-plane (tree/FAA `mean` rounds) deadline — NEXT-GEN-BOUNDARY
    # fix for the v6 slow leak: plane lanes rode the generic 120 s while
    # the inter-relay partial hop + inter-node window jitter (a peer box
    # mid-checkpoint-drain stalls 200 s+) routinely missed it — relay_c
    # showed climbing single-node expiries (msa_indexer 23+) and late
    # contributions bouncing off expired rounds (contribution_errors
    # 381/1176). FAA lanes carry epochs forward so this degrades quality
    # slowly rather than fataling — exactly why it hid. Sized as base +
    # hop/jitter margin (120 + 180 pinned margin); deliberately NOT a
    # raise of the generic default (gdn2c gather budgets derive from it)
    # nor of csrda's own S.
    # Default 0 -> fall back to the generic round deadline (same knob
    # pattern as csrda's S); the DEPLOY script and launcher export 300 and
    # the launcher test pins that export, so the gen-5 "nobody set it"
    # class is covered by the tracked launch configs, not by a code
    # default that breaks every short-deadline harness.
    plane_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_PLANE_DEADLINE_S", "0") or 0.0
    )
    # gdn2c canonical gather lane deadline — v14 single-region-fold fix.
    # The lane's contributor spread is CROSS-BOX STEP SKEW (ramp-era 80
    # steps ~ 4+ min), the same class csrda pays for with S=480; on the
    # generic 120 s the committer expired single-region before the other
    # region's partial could even ship (partials shipped only at the local
    # deadline), and every boundary settled one deadline period late --
    # the ~85-step consensus bursts of the v9-v13 arc. Sized like S:
    # >= scaled-defer spread + relay hop. Default 480 IN CODE (the gen-5
    # lesson: a "0 -> generic" default is a missing inequality row).
    gdn2c_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_GDN2C_DEADLINE_S", "480") or 0.0
    )
    # DUAL DEADLINES (fix C): ONE deadline used to serve both local
    # contribution acceptance and cross-relay partial merging, and a
    # partial-created committer round restarted a FRESH full clock -- so a
    # cross-region partial regularly arrived after the committer already
    # deadline-committed, and 2/4-3/4-contributor commits were ROUTINE (the
    # inter-relay hop alone is ~45s). Now the lane deadline above closes
    # local ACCEPTANCE (the region freezes+ships its partial) while the
    # round COMMITS at this later clock, and both anchor to ONE round epoch
    # (the origin round's first-contribution wall stamp, propagated on the
    # partial wire) -- so the commit window is a fleet-wide fact, not a
    # per-relay restart, AND a bound: every round resolves (commit or
    # tombstone) by epoch + commit_deadline even with a single contributor,
    # which is what keeps a fast box's solo rounds from piling up
    # unresolved (gen-14 box-B: pending=47, 523s without settlement).
    # Defaults: accept + 90 (csrda: hop ~45s + partial serialize/merge
    # margin) and accept + 45 (gdn2c: hop). 0/unset -> derive; keep commit
    # <= 2 x accept so the historical 2x client chains remain upper bounds.
    csrda_commit_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_CSRDA_COMMIT_DEADLINE_S", "0") or 0.0
    )
    gdn2c_commit_deadline_s: float = float(
        os.environ.get("MESH_BACKBONE_GDN2C_COMMIT_DEADLINE_S", "0") or 0.0
    )
    # Commit quorum in BOXES; sub-quorum rounds tombstone at deadline so all
    # boxes uniformly error-feed. min(value, declared node count) applies.
    csrda_quorum: int = int(os.environ.get("MESH_BACKBONE_CSRDA_QUORUM", "2"))
    # Sized for the BATCH RAMP's fastest cadence, RAM-bounded (WSC §12.3):
    # min(2 x deadline / min_step_time, ram_budget / (R x accum_bytes)).
    # At the launch ramp (accum 2->15, min step ~0.83 s from
    # mesh/runtime/batch_ramp.min_step_time_s) the deadline-chained term is
    # ~290 open rounds, but 128 x ~224 MB x R=2 ~= 57 GB is the honest RAM
    # ceiling on the 125 GB relays (reduce for R>2) — beyond the cap, round
    # CREATION gets
    # retryable backpressure and EF re-offers (bounded, designed); healthy
    # fleets complete rounds in seconds, so actual open count tracks skew,
    # not the deadline product.
    # Latency x arrival (integration r2 #1): healthy WAN rounds measured
    # ~200 s on the A/B pair, ramp-peak arrival 1.21 rounds/s -> ~242
    # simultaneously live -> 256, or the cap backpressures HEALTHY early-
    # ramp operation. RAM, stated honestly: 256 x ~224 MB local = 57 GB;
    # committer rounds retain (R-1) peer partials (~half the rounds at
    # R=2) -> ~86 GB worst on the 125 GB relays with results/ingress on
    # top -- R=2 on 125 GB boxes ONLY; halve at R=4 or smaller relays.
    csrda_max_active: int = int(
        os.environ.get("MESH_BACKBONE_CSRDA_MAX_ACTIVE", "256")
    )
    csrda_max_contrib_bytes: int = int(
        os.environ.get("MESH_BACKBONE_CSRDA_MAX_CONTRIB_BYTES",
                       str(64 * 1024 * 1024))
    )
    # Per-ORIGIN admission rate (contributions per minute per node),
    # derived from the BATCH RAMP's worst-case cadence, never the
    # steady-state step time: one fragment contribution per box per step
    # is ~10/min at the full-batch 6.2 s step but ~73/min at the ramp's
    # opening ~0.83 s steps (mesh/runtime/batch_ramp.py::
    # worst_case_rounds_per_minute — coordinate with that helper, never
    # hardcode the ratio). 240/min gives the ramp peak ~3.3x headroom
    # while still bounding any single origin's decode-and-fold work (the
    # atlas-h incident was a RETENTION failure, not an admission rate —
    # the two are not comparable; the store byte budget is that guard).
    # Refusals reuse the retryable `csrda_backpressure` class: the delta
    # stays in the sender's EF and re-offers.
    csrda_max_contribs_per_min: int = int(
        os.environ.get("MESH_BACKBONE_CSRDA_MAX_CONTRIBS_PER_MIN", "240")
    )
    csrda_result_ram_ttl_s: float = float(
        os.environ.get("MESH_BACKBONE_CSRDA_RESULT_RAM_TTL_S", "900")
    )
    csrda_result_ram_max: int = int(
        os.environ.get("MESH_BACKBONE_CSRDA_RESULT_RAM_MAX", "32")
    )
    # Canonical production encoding (WSC_CSRDA_MERGE.md §12): hq4 both
    # ways. f32 downlink was ~5× the hq4 contribution (ae14 rank0:
    # csrda_rx 6.9 GB vs tx 1.3 GB) and blew the ≤25 Mbps/node budget.
    csrda_result_dtype: str = os.environ.get(
        "MESH_BACKBONE_CSRDA_RESULT_DTYPE", "hq4"
    )
    peer_timeout_s: float = float(
        os.environ.get("MESH_BACKBONE_PEER_TIMEOUT_S", "120")
    )
    # Kept short and separate from peer_timeout_s: this one is on the
    # registration critical path, and a slow peer must not stall a joining
    # trainer for the bulk-transfer timeout.
    membership_timeout_s: float = float(
        os.environ.get("MESH_BACKBONE_MEMBERSHIP_TIMEOUT_S", "15")
    )
    peer_retries: int = int(os.environ.get("MESH_BACKBONE_PEER_RETRIES", "3"))
    max_rounds_retained: int = int(
        os.environ.get("MESH_BACKBONE_MAX_ROUNDS", "4096")
    )
    # RAM discipline for committed non-csrda rounds on store-backed relays:
    # a committed result stays in RAM this long (fast fetch path), then the
    # durable store serves it. The count cap above is byte-blind and was the
    # 2026-08-09 relay_d OOM: 16384 rounds was sized for metadata, but one
    # gdn2c gather round is a ~406 MB wire.
    result_ram_ttl_s: float = float(
        os.environ.get("MESH_BACKBONE_RESULT_RAM_TTL_S", "900")
    )
    # Byte budget across ALL retained committed non-csrda payloads,
    # oldest evicted first. Sized so the recent working set (the rounds the
    # fleet is actively fetching) stays RAM-served on a 125 GB relay while
    # history lives on disk.
    round_ram_bytes: int = int(
        os.environ.get("MESH_BACKBONE_ROUND_RAM_BYTES", str(8 * 1024 ** 3))
    )
    # v16 mailbox VALVE (atlas-h lesson applied to mailboxes): the item
    # cap alone let evidence/state fanout balloon to 7.2 GB on relay_d in
    # ~35 min behind starved consumers (v15) -- ~500 KB evidence items x
    # 8192 x per-composer boxes is a multi-GB ceiling per composer. Bytes
    # are the resource; bound them explicitly, whatever the upstream bug.
    mailbox_byte_budget: int = int(
        os.environ.get(
            "MESH_BACKBONE_MAILBOX_BYTE_BUDGET", str(256 * 1024 * 1024)
        )
        or 0
    )
    mailbox_max_items: int = int(
        os.environ.get("MESH_BACKBONE_MAILBOX_MAX_ITEMS", "8192")
    )
    mailbox_dedup_window: int = int(
        os.environ.get("MESH_BACKBONE_DEDUP_WINDOW", "65536")
    )
    # Canonical trunk chain: cap on one CID-addressed payload a holder
    # hands the relay (an absolute fragment snapshot: references + fp32
    # momentum). Offers stay under csrda_max_contrib_bytes.
    trunk_max_blob_bytes: int = int(
        os.environ.get("MESH_BACKBONE_TRUNK_MAX_BLOB_BYTES", str(4 * 1024 ** 3))
    )
    # Empty = in-memory only. Opt-in rather than defaulted to a path: a
    # default would make every process in a test or a colocated deployment
    # silently share one database and corrupt each other's state.
    store_path: str = os.environ.get("MESH_BACKBONE_STORE", "")
    mailbox_ttl_s: float = float(
        os.environ.get("MESH_BACKBONE_MAILBOX_TTL_S", "86400")
    )
    # Silent-composer mailbox retirement: MESH_BACKBONE_DEAD_COMPOSER_S
    # (default 600, 0 disables). Read live by `_dead_composer_s` so the
    # kill switch does not require reconstructing the servicer. Not a
    # field -- Deliver refuse and the sweeper both re-read the env.
    round_ttl_s: float = float(
        os.environ.get("MESH_BACKBONE_ROUND_TTL_S", "3600")
    )
    cleanup_interval_s: float = float(
        os.environ.get("MESH_BACKBONE_CLEANUP_INTERVAL_S", "300")
    )
    region_endpoints: dict = field(default_factory=dict)
    dyn_enable: bool = False
    # Abuse & DoS caps for evidence_batch / mailbox streams (Items 4 & 7)
    max_evidence_batch_bytes: int = 32 * 1024 * 1024
    max_mailbox_item_bytes: int = 128 * 1024 * 1024
    max_evidence_items_per_sender_min: int = 4096
    max_evidence_bytes_per_sender_min: int = 512 * 1024 * 1024


def _listener_probe_target(listen_host, bound_port):
    """Probe a specific bind host; wildcard binds use same-family loopback."""
    host = listen_host.strip('[]')
    if host in {'0.0.0.0', '::'}:
        host = '::1' if ':' in host else '127.0.0.1'
    return f'[{host}]:{bound_port}' if ':' in host else f'{host}:{bound_port}'



# Under a sealed relay tier policy the start-time ping of the relay's own listener is repeated when
# it only times out or finds the listener not yet reachable (a loaded host, many relays starting at
# once). One attempt, as before, without the sealed policy. A reply from another process is never
# retried.
SELF_PROBE_SEALED_ATTEMPTS = 10


# Under a sealed relay tier policy the relay shortens the interpreter's switch interval. A relay
# with tens of learners nearly always has a thread running interpreter code; a thread coming back
# from a blocking call (control store reply, file status, database read) then waits up to one
# switch interval for the interpreter lock. At the default 5 ms a head publish with a few hundred
# such calls spends most of its time in that wait (an unpublished measurement). Not sealed: untouched.
SEALED_RELAY_SWITCH_INTERVAL_S = 0.0005


def apply_sealed_switch_interval(run_object):
    """Set the short switch interval when the run object seals a relay tier policy; else do nothing."""
    if not (isinstance(run_object, dict) and isinstance(run_object.get("relay_tier_policy"), dict)):
        return None
    import sys as _sys
    from mesh.control import relay_capacity as _relay_capacity    # sealed relay_capacity.switch_interval_us only
    _interval_s = _relay_capacity.switch_interval_s(run_object) or SEALED_RELAY_SWITCH_INTERVAL_S
    _sys.setswitchinterval(_interval_s)
    logger.info("RELAY_SWITCH_INTERVAL sealed relay tier policy: interpreter switch interval %.4f s", _interval_s)
    return _interval_s


def _sealed_relay_tier(runtime) -> bool:
    ro = getattr(runtime, "ro", None)
    return isinstance(ro, dict) and isinstance(ro.get("relay_tier_policy"), dict)


def self_probe(ping, *, attempts: int, label: str = ""):
    """Call ``ping`` up to ``attempts`` times; only a deadline or an unavailable listener is retried."""
    last = None
    for attempt in range(max(1, int(attempts))):
        try:
            return ping()
        except grpc.RpcError as exc:
            code = exc.code() if callable(getattr(exc, "code", None)) else None
            if code not in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE):
                raise
            last = exc
            logger.warning("RELAY_SELF_PROBE_RETRY attempt=%d/%d target=%s status=%s", attempt + 1, attempts, label, code)
    raise last


def serve(
    config: BackboneConfig,
    *,
    dyn_enable=None,
    dyn_dispatcher=None,
    dyn_max_concurrency=16,
    dyn_run_object=None,
    allow_legacy_unmarked: bool = False,
):
    servicer = BackboneServicer(config, dyn_enable=dyn_enable, dyn_dispatcher=dyn_dispatcher, dyn_max_concurrency=dyn_max_concurrency)
    if isinstance(dyn_run_object, dict):
        servicer.dyn_run_object = dyn_run_object
    servicer._listener_ready = False
    from .dyn_relay.diagnostics import TrafficInterceptor
    disp = getattr(servicer, "dyn_dispatcher", None)
    runtime = getattr(getattr(disp, "context", None), "relay_runtime", None)
    _sealed_ro = (
        dyn_run_object
        if isinstance(dyn_run_object, dict)
        else (getattr(runtime, "ro", None) if runtime is not None else None)
    )
    if isinstance(_sealed_ro, dict):
        from mesh.control import production_policy as _PP
        from mesh.native import activate_from_run_object as _activate_native_kernels
        from .tls import set_sealed_transport_security as _set_sealed_tls
        _PP.enforce_trusted_process_run_object_policy(
            _sealed_ro,
            allow_legacy_unmarked=allow_legacy_unmarked,
            where="backbone-serve",
        )
        _activate_native_kernels(_sealed_ro)
        _set_sealed_tls(_sealed_ro)
    apply_sealed_switch_interval(_sealed_ro)
    classed_active = bool(getattr(disp, "_classed_enabled", False))
    if classed_active:
        try:
            import resource as _resource
            _soft, _hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            _want = min(65536, _hard if _hard > 0 else 65536)
            if _soft < _want:
                _resource.setrlimit(_resource.RLIMIT_NOFILE, (_want, _hard))
        except (OSError, ValueError):
            pass
    interceptors = [TrafficInterceptor(runtime.traffic)] if runtime is not None else []
    # Sealed relay_tier_policy.worker_processes (2 or more): this process becomes the writer behind a
    # local socket and that many front worker processes share the public port (relay_workers.py).
    # Absent or 1: _n_workers is 0 and nothing below differs from a relay without the key.
    from . import relay_workers as _rw
    _n_workers = _rw.sealed_worker_count(_sealed_ro)
    _worker_sup = None
    _tls_binding = None
    from .tls import (
        ENV_GRPC_TLS_CA,
        ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH,
        ENV_GRPC_TLS_RUN_GENESIS_ID,
        _normalize_run_genesis_bytes,
        get_sealed_run_genesis_id,
        grpc_tls_enabled,
        make_tls_run_binding_interceptor,
    )
    if grpc_tls_enabled():
        raw_rg = (
            (runtime.binding.get("run_genesis_id") if runtime is not None and isinstance(getattr(runtime, "binding", None), dict) else None)
            or get_sealed_run_genesis_id()
            or os.environ.get(ENV_GRPC_TLS_RUN_GENESIS_ID)
        )
        run_gen_bytes = _normalize_run_genesis_bytes(raw_rg)
        ca_path = os.environ.get(ENV_GRPC_TLS_CA, "").strip()
        req_cli = os.environ.get(ENV_GRPC_TLS_REQUIRE_CLIENT_AUTH, "0").strip().lower() in ("1", "true", "yes", "on")
        from pathlib import Path as _Path
        if run_gen_bytes is not None and ca_path and _Path(ca_path).is_file():
            interceptors.append(
                make_tls_run_binding_interceptor(
                    run_gen_bytes,
                    _Path(ca_path).read_bytes(),
                    require_client_cert=req_cli,
                )
            )
            _tls_binding = {"run_genesis_hex": run_gen_bytes.hex(), "ca_path": ca_path, "require_client_cert": bool(req_cli),
                            "pq_kex": __import__("mesh.runtime.backbone.pq_kex", fromlist=["sealed_mode"]).sealed_mode()}
    if _n_workers:
        interceptors = [_rw.make_forward_interceptor(_rw.local_handler(servicer)), *interceptors]
    if classed_active:
        from .admission_control import ClassedServerExecutor, make_control_routing_interceptor
        ctrl_slots = int(getattr(disp, "_class_limits", {}).get("control", 64))
        control_workers = max(16, min(128, ctrl_slots * 2))
        server_executor = ClassedServerExecutor(
            control_workers=control_workers,
            bulk_workers=max(8, config.workers),
            pool_factory=_mesh_threads.ThreadPoolExecutor,
        )
        interceptors = [make_control_routing_interceptor(server_executor), *interceptors]
    else:
        server_executor = _mesh_threads.ThreadPoolExecutor(max_workers=config.workers)
    server = grpc.server(
        server_executor,
        interceptors=interceptors,
        options=[
            ("grpc.max_send_message_length", _MAX_MESSAGE),
            ("grpc.max_receive_message_length", _MAX_MESSAGE),
            ("grpc.keepalive_time_ms", 20000),
            ("grpc.keepalive_permit_without_calls", 1),
            # The SERVER must permit the cadence its clients use, or gRPC
            # answers a keepalive with GOAWAY/ENHANCE_YOUR_CALM and tears the
            # connection down mid-relay. Defaults reject anything more often
            # than every 5 minutes and forbid pings without active calls,
            # while trainers and peer backbones both ping every 20s on idle
            # channels -- observed as "Received a GOAWAY with error code
            # ENHANCE_YOUR_CALM" and dropped cross-region relays.
            ("grpc.http2.min_ping_interval_without_data_ms", 10000),
            ("grpc.http2.max_ping_strikes", 0),
            ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
            ("grpc.so_reuseport", 0),
        ],
    )
    pb_grpc.add_BackboneServicer_to_server(servicer, server)
    if hasattr(servicer, "dyn_dispatcher"):
        from .dyn_service import mount_servicer
        mount_servicer(server, servicer)
        from .relay_membership_rpc import (
            mount_relay_membership_servicer,
            should_mount_relay_membership,
        )
        if should_mount_relay_membership(runtime):
            mount_relay_membership_servicer(server, runtime)
    from mesh.runtime.indexer_faa_transport import register_from_env
    servicer.indexer_faa_store = register_from_env(server, config, dyn_enable=servicer.dyn_enable)
    from mesh.runtime.checkpoint_authority import start_relay_worker
    # Load any persisted fence before accepting the first restarted RPC.
    servicer.checkpoint_wave_worker = start_relay_worker(servicer, start=False)
    # Prepare every worker/import before binding: gRPC's bind can accept TCP
    # before start(), so TCP reachability alone is never a readiness signal.
    from .tls import add_grpc_server_port, make_grpc_channel
    listen_host = os.environ.get("MESH_DYN_LISTEN_HOST", "0.0.0.0")
    listen_address = f"[{listen_host.strip('[]')}]" if ":" in listen_host else listen_host
    try:
        if _n_workers:
            _local_target, _worker_sup = _rw.attach_writer(
                server, servicer, config, _n_workers, listen_host=listen_host, tls_binding=_tls_binding)
            from mesh.control import relay_capacity as _relay_capacity    # sealed relay_capacity.switch_interval_us only
            if _relay_capacity.switch_interval_s(_sealed_ro) is not None:
                _worker_sup.spec["switch_interval_s"] = _relay_capacity.switch_interval_s(_sealed_ro)
            if _relay_capacity.worker_health_probe_s(_sealed_ro) is not None:
                _worker_sup.spec["health_probe_s"] = _relay_capacity.worker_health_probe_s(_sealed_ro)
            bound_port = int(config.port)
        else:
            bound_port = add_grpc_server_port(server, f"{listen_address}:{config.port}")
        if not bound_port:
            raise RuntimeError("relay listen address could not be bound")
        server.start()
        if _worker_sup is not None:
            servicer._relay_worker_supervisor = _worker_sup
            _worker_sup.start()
            if not _worker_sup.wait_ready(90.0):
                raise RuntimeError("relay worker processes did not start serving the public port in 90 s")
        probe_target = _listener_probe_target(listen_host, bound_port)
        # [DECISION] One bounded, read-only Ping through the real listener,
        # without wait_for_ready; verify this process, not a reused endpoint.
        def _ping_own_listener():
            with make_grpc_channel(probe_target, apply_dial_map=False) as channel:
                return pb_grpc.BackboneStub(channel).Ping(pb.PingRequest(), timeout=3.0)

        try:
            probe = self_probe(
                _ping_own_listener,
                attempts=SELF_PROBE_SEALED_ATTEMPTS if _sealed_relay_tier(runtime) else 1,
                label=probe_target,
            )
            if probe.serving_uuid != servicer.serving_uuid:
                raise RuntimeError("probe reached another process")
        except Exception as exc:
            raise RuntimeError(f"relay listener self-probe failed for {probe_target}: {exc}") from exc
        probe_unix_ns = time.time_ns()
        if runtime is not None:
            runtime.listener_started(probe_unix_ns)
        servicer._listener_ready = True
    except BaseException:
        # Fail closed; never leave an unqualified server listening or publish
        # back on a failed probe. The runtime also withdraws its local notice.
        if runtime is not None:
            try:
                runtime.announce_down()
            except Exception:
                logger.exception("failed to announce unqualified relay listener down")
        if _worker_sup is not None:
            _worker_sup.stop()
        server.stop(grace=0).wait()
        servicer.shutdown()
        raise
    if servicer.checkpoint_wave_worker is not None:
        servicer.checkpoint_wave_worker.start()
        def _stop_checkpoint_worker():
            server.wait_for_termination()
            servicer.checkpoint_wave_worker.stop.set()
            servicer.checkpoint_wave_worker.channel.close()
        _mesh_threads.Thread(target=_stop_checkpoint_worker,name='checkpoint-authority-lifetime',daemon=True).start()
    logger.info(
        "backbone up: region=%s endpoint=%s port=%d peers=%s",
        config.region, config.self_endpoint, config.port, list(config.peers),
    )
    return server, servicer
