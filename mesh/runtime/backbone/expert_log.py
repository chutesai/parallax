"""Expert Version Log (EVL): relay-side append log + verified replica bank.

EXPERT_VERSION_LOG.md section 3.1. Owner state artifacts (MEXP1 frames)
are appended ONCE per unique publication to a per-run log in the backbone
store (blob = the complete frame; the ``expert_log`` row is the index),
then fed to a replica bank on ONE applier thread per run: keyframes
install under the (epoch, term, version) monotonic law, patches apply only
when they chain from the bank's exact (version, checksum), anything else
parks behind a version gap until a keyframe (or the missing patch) closes
it. Every install is checksum-verified through the trainer codec, so the
relay never serves state it has not verified against the owner's stamped
``new_checksum``.

From the bank a relay serves, per key, exactly one of:

* a CONSOLIDATED PATCH ``have -> tail`` when it can reconstruct the codes
  the consumer holds (nearest retained snapshot <= have.version, then the
  logged patches up to it) and their checksum equals the consumer's;
* the ABSOLUTE at the tail otherwise.

Bounded catch-up regardless of lag: at most one absolute per changed key.

Threading contract:

* ``append`` is TORCH-FREE and cheap (parse + sqlite + blob write + queue)
  -- it sits on the relay's Deliver/PublishState handler path;
* the applier thread is the only mutator of bank slots;
* ``plan`` clones tensors under the bank lock and encodes outside it, on
  the caller's (serving) thread; torch is imported lazily and only on
  those paths. A torch-less host fails loudly at ``start()`` -- a relay
  that cannot verify cannot serve.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import collections
import contextlib
import itertools
import json
import os
import logging
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from mesh.runtime.backbone.dyn_handlers.publication import PublicationReader

from mesh.runtime.async_expert_state import (
    ExpertStateArtifact,
    ExpertStateKey,
    ExpertStateManifest,
)
from mesh.runtime.backbone.store import (
    CorruptBlob,
    keyframe_head_fields_from_frame,
)

logger = logging.getLogger(__name__)


def _require_legacy_evl(*, authorized: bool = False):
    if os.environ.get('MESH_DYN_ENABLE') == '1' and not authorized:
        from mesh.wire.status import DynError, DynStatus
        raise DynError(DynStatus.UNSUPPORTED_VERSION, 'legacy EVL lacks committed HeadRecord coverage')


def _plan_budget() -> tuple[int, float]:
    """(max items per page, planning wall budget in seconds) for
    ExpertVersionLog.plan. Defaults 512 items / 15 s: with ~0.1 s per
    consolidated reconstruction on the python relay a page always plans
    inside the consumer's 120 s stream deadline with room to stream it."""
    try:
        max_items = int(
            os.environ.get("MESH_BACKBONE_EVL_PAGE_MAX_ITEMS", "512") or 512
        )
    except ValueError:
        max_items = 512
    try:
        budget_s = float(
            os.environ.get("MESH_BACKBONE_EVL_PLAN_BUDGET_S", "15") or 15.0
        )
    except ValueError:
        budget_s = 15.0
    return max(1, max_items), max(0.5, budget_s)


def _absolute_share() -> float:
    """Fraction of a page's items, bytes and planning budget that absolutes
    may take while cheap keys (a logged patch / chain, 1..ABSOLUTE_LAG behind
    a valid base) still wait. Default 0.5; the share is never zero items, so
    missing keys always progress, and it lifts once no cheap key remains."""
    try:
        share = float(
            os.environ.get("MESH_BACKBONE_EVL_ABSOLUTE_SHARE", "0.5") or 0.5
        )
    except ValueError:
        share = 0.5
    return min(1.0, max(0.0, share))


def _applied_for(row: dict, view) -> bool:
    """A log row the bank installed: marked applied, or the very row the
    view's slot was built from (its mark may still sit in the applier's
    unflushed bookkeeping batch)."""
    return bool(int(row.get("applied", 0))) or int(row["lsn"]) == int(view.lsn)


def _ingest_max_lag() -> int:
    """Applier lag (rows appended but not yet processed) above which NEW
    ingest is refused ``ingest_busy`` until the lag is back under half of
    it. ``MESH_BACKBONE_EVL_INGEST_MAX_LAG`` (default 2000); <= 0 disables."""
    try:
        return int(os.environ.get("MESH_BACKBONE_EVL_INGEST_MAX_LAG", "2000") or 2000)
    except ValueError:
        return 2000


def _encode_slots() -> threading.BoundedSemaphore | None:
    """Concurrent absolute encodes a relay's planners may run (b134 relay_d:
    every SyncExperts handler encoding a multi-MB absolute at once fed the
    GIL convoy). ``MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES``; default
    max(8, cpus // 2): a cap of 2 serialized the startup census (every
    consumer needs a fresh absolute per key; bench 2026-09-24: lag peak
    314 s vs 191 s uncapped), while a bound near the core count still
    stops 1024 grpc workers from encoding at once. <= 0 lifts the cap."""
    default = max(8, (os.cpu_count() or 2) // 2)
    try:
        cap = int(
            os.environ.get("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", "")
            or default
        )
    except ValueError:
        cap = default
    return threading.BoundedSemaphore(cap) if cap > 0 else None


# _absolute(bounded=True) result when every encode slot is taken: the
# planner serves what it has and truncates the page instead of queueing.
_ENCODE_BUSY = object()


def _serve_chain_enabled() -> bool:
    """Whether plan() serves a lagging consumer the owner's LOGGED patch
    chain (held -> held+1 -> ... -> tail, stored frames, no reconstruction)
    before falling back to a relay-built consolidation. Off = the pre-r38
    law (one step: logged patch; more: consolidation/absolute)."""
    return os.environ.get("MESH_BACKBONE_EVL_SERVE_CHAIN", "1") != "0"

# Pseudo composer id under which journal-tap mail records of EVL appends
# are filed (sequence = lsn), so the A0 tap catalogs every logged frame
# without a real mailbox row existing for it.
EVL_JOURNAL_CID = 999_998

_CODEC = "federated-relora-state-v2"
_ARTIFACT_MAGIC = b"MEXP1\0"
_ARTIFACT_HEADER = struct.Struct("<6sI")
_WIRE_KEY_RE = re.compile(r"^moe(\d{1,9})\.expert(\d{1,9})$")
_SNAP_UPDATE_RE = re.compile(r"^evl-snap-(\d{1,18})$")

_COUNTERS = (
    "evl_appended", "evl_duplicates", "evl_refused", "evl_applied",
    "evl_gaps", "evl_gap_healed", "evl_snapshots", "evl_consolidated_served",
    "evl_absolutes_served", "evl_cache_hits", "evl_consumer_ahead",
    "evl_bytes_served", "evl_apply_failures",
    # Extras (not in the relay's canonical list; harmless additions).
    "evl_stale_skipped", "evl_snapshot_hits", "evl_parked", "evl_rows_unusable_blob",
    "evl_frame_cache_hits", "evl_frame_cache_misses", "evl_blob_disk_reads",
    "evl_step_memo_hits", "evl_slot_clones_avoided",
    "evl_slot_tensor_evictions", "evl_slot_tensor_reloads",
    "evl_slot_pin_invariant_violations", "evl_rows_quarantined",
    "evl_hydration_inflight_waits", "evl_hydration_singleflight_coalesced",
    "evl_hydration_retries", "evl_build_singleflight_coalesced",
)


def _hydration_inflight_budget_bytes(slot_budget: int | None) -> int | None:
    """Byte cap on concurrent in-flight slot hydrations (prevents burst OOM)."""
    raw = os.environ.get("MESH_EVL_HYDRATION_INFLIGHT_BYTES")
    if raw is not None and raw != "":
        try:
            val = int(raw)
        except ValueError:
            val = 0
        return None if val <= 0 else val
    if slot_budget is None:
        return None
    return max(64 * 1024 * 1024, int(slot_budget))


def _slot_tensor_budget_bytes() -> int | None:
    """Default in-memory byte cap for decoded EVL slot tensors (None = unbounded).

    Bounded slots are enabled strictly via the sealed RunObject ``expert_lane_config``
    (``extract_expert_lane_policy``) or explicit constructor argument, never ``os.environ``.
    """
    return None


def _frame_cache_max_bytes() -> int:
    """Default in-memory LRU cache budget for verified MEXP1 frames served by EVL (256 MiB).

    Overrides come strictly from the sealed RunObject ``expert_lane_config`` or
    explicit constructor argument, never ``os.environ``.
    """
    return 256 * 1024 * 1024


class _FrameLRUCache:
    """Thread-safe byte-bounded LRU cache for immutable content-addressed frames."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._used = 0

    def get(self, cid: str) -> bytes | None:
        if self.max_bytes <= 0:
            return None
        with self._lock:
            val = self._entries.get(cid)
            if val is not None:
                self._entries.move_to_end(cid)
            return val

    def put(self, cid: str, frame: bytes) -> None:
        if self.max_bytes <= 0 or not cid:
            return
        size = len(frame)
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._entries.pop(cid, None)
            if old is not None:
                self._used -= len(old)
            while self._entries and self._used + size > self.max_bytes:
                _k, evicted = self._entries.popitem(last=False)
                self._used -= len(evicted)
            self._entries[cid] = frame
            self._used += size

    def delete(self, cid: str) -> None:
        with self._lock:
            old = self._entries.pop(cid, None)
            if old is not None:
                self._used -= len(old)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._used = 0


@dataclass(frozen=True)
class _SlotMeta:
    """Lightweight scalar snapshot of a slot (no tensor clones)."""

    key: ExpertStateKey
    version: int
    checksum: str
    membership_epoch: int
    writer_term: int
    lineage_epoch: int
    lsn: int

    def order_key(self) -> tuple[int, int, int]:
        return (int(self.membership_epoch), int(self.writer_term), int(self.version))

    def authority(self) -> tuple[int, int, int]:
        return (int(self.membership_epoch), int(self.writer_term), int(self.lineage_epoch))


def compute_state_root(run_id: str, items) -> str:
    """Digest of a bank's (wire_key -> version, checksum) map.

    ONE definition shared with the consumer: ``AsyncExpertStateReceiver
    .root()`` computes ``active_state_root`` over its active bank and the
    relay answers ``root_match`` by comparing against this, so the two
    MUST be the same function (spec section 3.1: "the applier's
    MerkleRootBook root over (wire_key -> version, checksum)"). ``run_id``
    is accepted for API symmetry but not mixed in -- the consumer's root
    is run-agnostic and roots are only ever compared inside a run-scoped
    RPC. Order-independent: leaves are sorted by wire_key inside the book.
    """
    from mesh.runtime.async_expert_state import active_state_root

    pairs = sorted((str(k), int(v), str(c)) for k, v, c in items)
    return active_state_root(pairs)


@dataclass(frozen=True)
class LogEntry:
    lsn: int
    run_id: str
    wire_key: str
    kind: str
    base_version: int
    new_version: int
    base_checksum: str
    new_checksum: str
    writer_term: int
    membership_epoch: int
    cid: str
    nbytes: int
    update_id: str
    stored_at: float


@dataclass
class _PendingAppend:
    fields: dict
    cid: str
    nbytes: int
    stored_at: float
    payload: bytes
    offered: tuple
    done: threading.Event = field(default_factory=threading.Event)
    result: tuple | None = None
    reason: str = ""


@dataclass(frozen=True)
class ServeItem:
    """One item of a sync plan. ``payload`` is the COMPLETE MEXP1 artifact
    frame (``ExpertStateArtifact.to_bytes()``); ``kind`` is "patch"
    (consolidated ``base_version -> new_version``) or "keyframe" (the
    absolute at the tail, ``base_version == -1``)."""

    wire_key: str
    kind: str
    cid: str
    base_version: int
    new_version: int
    new_checksum: str
    nbytes: int
    payload: bytes


def _durable_fleet_clock(clock):
    """The EVL retains a publication's fleet clock only for a NON-terminal
    restart drain record (NEXT section 5 (0): the record must survive
    snapshot, consolidation and plan rebuild until the drain closes) and for
    a live-pinned (versioned) head policy, which a rebuilt head must carry
    for joiners. Ordinary clock fields drop exactly as before the drain.
    One definition (expert_owner_hosts.durable_fleet_clock): the slot's host
    signs this reduction and a learner verifies it."""
    from mesh.runtime.expert_owner_hosts import durable_fleet_clock

    return durable_fleet_clock(clock)


@dataclass
class _Slot:
    """One key's verified replica state (CPU tensors)."""

    key: ExpertStateKey
    codes: object
    alphas: object
    carry: object
    scale_version: int
    version: int
    checksum: str
    contribution_sequences: object
    membership_epoch: int
    writer_term: int
    assignment_revision: int
    source_step: int
    activation_step: int
    last_restart_version: int
    latest_update_id: str
    lsn: int
    # Owner lineage epoch (2026-09-09): part of the authority tuple so a
    # lineage-reset keyframe at the held version re-roots the bank.
    lineage_epoch: int = 0
    scale_rows: tuple[int, int] | None = None
    fold_cadence: dict | None = None
    restart_rewarm_steps: int = 0
    fleet_fold_clock: dict | None = None
    # Cached scalar tensor counts so evicted slots check geometry without disk I/O.
    code_numel: int = 0
    alpha_numel: int = 0
    carry_numel: int = 0
    contributor_numel: int = 0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        if self.codes is not None and self.code_numel == 0:
            self.code_numel = int(self.codes.numel())
        if self.alphas is not None and self.alpha_numel == 0:
            self.alpha_numel = int(self.alphas.numel())
        if self.carry is not None and self.carry_numel == 0:
            self.carry_numel = int(self.carry.numel())
        if self.contribution_sequences is not None and self.contributor_numel == 0:
            self.contributor_numel = int(self.contribution_sequences.numel())

    def tensors_loaded(self) -> bool:
        return (
            self.codes is not None
            and self.alphas is not None
            and self.carry is not None
            and self.contribution_sequences is not None
        )

    def tensor_bytes(self) -> int:
        total = 0
        for t in (self.codes, self.alphas, self.carry, self.contribution_sequences):
            if t is not None:
                total += int(t.numel()) * int(t.element_size())
        return total

    def evict_tensors(self) -> int:
        freed = self.tensor_bytes()
        self.codes = None
        self.alphas = None
        self.carry = None
        self.contribution_sequences = None
        return freed

    def order_key(self) -> tuple[int, int, int]:
        # (epoch, term, version): the shape materialize_head's minimum_order
        # compares against; the lineage epoch orders same-version re-roots
        # through authority() only.
        return (
            int(self.membership_epoch), int(self.writer_term),
            int(self.version),
        )

    def authority(self) -> tuple[int, int, int]:
        return (int(self.membership_epoch), int(self.writer_term), int(self.lineage_epoch))

    def meta(self) -> "_SlotMeta":
        return _SlotMeta(
            key=self.key,
            version=int(self.version),
            checksum=str(self.checksum),
            membership_epoch=int(self.membership_epoch),
            writer_term=int(self.writer_term),
            lineage_epoch=int(self.lineage_epoch),
            lsn=int(self.lsn),
        )

    def clone(self) -> "_Slot":
        return _Slot(
            key=self.key,
            codes=self.codes.clone() if self.codes is not None else None,
            alphas=self.alphas.clone() if self.alphas is not None else None,
            scale_rows=self.scale_rows,
            carry=self.carry.clone() if self.carry is not None else None,
            scale_version=self.scale_version,
            version=self.version,
            checksum=self.checksum,
            contribution_sequences=(
                self.contribution_sequences.clone()
                if self.contribution_sequences is not None else None
            ),
            membership_epoch=self.membership_epoch,
            writer_term=self.writer_term,
            assignment_revision=self.assignment_revision,
            source_step=self.source_step,
            activation_step=self.activation_step,
            last_restart_version=self.last_restart_version,
            fold_cadence=self.fold_cadence,
            fleet_fold_clock=self.fleet_fold_clock,
            restart_rewarm_steps=self.restart_rewarm_steps,
            latest_update_id=self.latest_update_id,
            lsn=self.lsn,
            lineage_epoch=self.lineage_epoch,
            code_numel=self.code_numel,
            alpha_numel=self.alpha_numel,
            carry_numel=self.carry_numel,
            contributor_numel=self.contributor_numel,
        )


_codec_cache = None


def _codec():
    """(torch, decode, encode) -- imported lazily so the module import and
    the ``append`` path stay torch-free."""
    global _codec_cache
    if _codec_cache is None:
        try:
            import torch

            from mesh.runtime.federated_relora_state import (
                decode_federated_expert_state,
                encode_federated_expert_state,
            )
        except Exception as exc:  # noqa: BLE001 - torch-less relay
            raise RuntimeError(
                "the EVL replica bank needs torch and the trainer codec "
                "on this host"
            ) from exc
        _codec_cache = (
            torch, decode_federated_expert_state, encode_federated_expert_state,
        )
    return _codec_cache


def _parse_manifest(frame: bytes) -> ExpertStateManifest | None:
    """Torch-free manifest lift of one MEXP1 frame (envelope already
    validated by ``keyframe_head_fields_from_frame``)."""
    try:
        raw = bytes(frame)
        magic, manifest_len = _ARTIFACT_HEADER.unpack_from(raw)
        if magic != _ARTIFACT_MAGIC:
            return None
        end = _ARTIFACT_HEADER.size + int(manifest_len)
        decoded = json.loads(raw[_ARTIFACT_HEADER.size:end])
        if not isinstance(decoded, dict):
            return None
        return ExpertStateManifest.from_wire_dict(decoded)
    except Exception:  # noqa: BLE001 - never raises into the ingest path
        return None


def _key_from_wire(wire_key: str) -> ExpertStateKey | None:
    match = _WIRE_KEY_RE.match(str(wire_key))
    if match is None:
        return None
    return ExpertStateKey(
        layer_index=int(match.group(1)), expert_id=int(match.group(2))
    )


def _entry_from_row(row: dict) -> LogEntry:
    return LogEntry(
        lsn=int(row["lsn"]), run_id=str(row["run_id"]),
        wire_key=str(row["wire_key"]), kind=str(row["kind"]),
        base_version=int(row["base_version"]),
        new_version=int(row["new_version"]),
        base_checksum=str(row["base_checksum"]),
        new_checksum=str(row["new_checksum"]),
        writer_term=int(row["writer_term"]),
        membership_epoch=int(row["membership_epoch"]),
        cid=str(row["cid"]), nbytes=int(row["nbytes"]),
        update_id=str(row["update_id"]), stored_at=float(row["stored_at"]),
    )


class ExpertVersionLog:
    """Per-run append log + replica bank + sync planner (see module doc)."""

    def __init__(
        self, run_id: str, store, *, snapshot_every: int = 8,
        retain_snapshots: int = 2, record: Callable | None = None,
        journal: bool = True,
        on_gap=None,
        on_quarantine=None,
        legacy_expert_lane_authorized: bool = False,
        expert_lane_config: Mapping[str, Any] | None = None,
        allow_epoch_reroot: bool = False,
    ) -> None:
        self.run_id = str(run_id)
        self.store = store
        self.snapshot_every = max(1, int(snapshot_every))
        self.retain_snapshots = max(1, int(retain_snapshots))
        self._record_cb = record
        self._journal = bool(journal)
        self._legacy_expert_lane_authorized = bool(legacy_expert_lane_authorized)
        self._allow_epoch_reroot = bool(allow_epoch_reroot)
        # Bank lock: slots, parked rows, root cache. RLock so the applier's
        # install -> snapshot -> retention -> retry-parked chain can nest.
        self._lock = threading.RLock()
        # Ingest lock: makes dedupe + insert + enqueue atomic and keeps
        # queue order == lsn order across concurrent handler threads.
        self._ingest_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._slots: dict[str, _Slot] = {}
        self._version_timestamps: dict[str, collections.OrderedDict[int, float]] = {}
        try:
            from mesh.control import cache_budget as _cb
            _cb.register_evl(self)
        except Exception:  # noqa: BLE001 - telemetry registration never blocks init
            pass
        self._parked: dict[str, list[LogEntry]] = {}
        # Gap hook (genesis self-heal): called as on_gap(run_id, wire_key)
        # on the applier thread whenever a patch parks for a missing base.
        # The relay turns it into a repair_request mail to the key's owner.
        self._on_gap = on_gap
        # Contributor-vector length pinned by the first install (the live
        # decoder's expected_contributor_count); every later frame must match.
        self._contributor_count: int | None = None
        # Global code geometry (experts are homogeneous per run), pinned
        # by the first install and re-pinned on recovery.
        self._code_numel: int | None = None
        self._admit: dict[str, tuple[int, int]] = {}
        # GROUP COMMIT (51f5 census burst): handler threads never touch the
        # store lock. append() parses + writes the blob, then hands the row
        # to ONE writer thread that commits every pending row in a single
        # transaction (every ~MESH_EVL_COMMIT_MS or MESH_EVL_COMMIT_ROWS)
        # and signals the waiters; the ack still means durable.
        self._writer_cv = threading.Condition()
        self._writer_pending: collections.deque = collections.deque()
        self._writer_thread: threading.Thread | None = None
        # Appliers: N key-partitioned workers (crc32(wire_key) % N) reading
        # the DURABLE log in lsn order from a persisted cursor -- no
        # in-memory queue can fill, and a restart resumes where it left.
        self._workers = max(1, int(os.environ.get("MESH_EVL_APPLIER_WORKERS", "4") or 4))
        self._cursors: dict[int, int] = {}
        self._worker_threads: list = []
        self._wake = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._done_cv = threading.Condition()
        self._applied_watermark = 0
        self._last_lsn = 0
        self._counters: dict[str, float] = {name: 0.0 for name in _COUNTERS}
        self._root_cache: str | None = None
        self._started = False
        # Per-thread seconds _absolute spent encoding + storing (plan's
        # budget-cut reason: absolute build vs lookup).
        self._absolute_build = threading.local()
        # wire_key -> ((lsn, version, checksum), cid) of the last absolute
        # served: repeat absolutes skip the evl_snapshots / evl_cache_get
        # SQL (b134 relay_d: ~half the planners queued on _evl_lock there).
        # A hint only -- the blob is still hash-verified and manifest-matched
        # against the slot; a new version (new lsn) misses.
        self._absolute_memo: dict[str, tuple[tuple[int, int, str], str]] = {}
        self._expert_lane_config = dict(expert_lane_config) if expert_lane_config is not None else None
        from mesh.runtime.legacy_expert_profile import extract_expert_lane_policy

        _pol = extract_expert_lane_policy(self._expert_lane_config)
        self._expert_policy = _pol
        _fc_bytes = (
            int(_pol.frame_cache_bytes)
            if _pol.frame_cache_bytes is not None
            else _frame_cache_max_bytes()
        )
        self._frame_cache = _FrameLRUCache(_fc_bytes)
        self._slot_tensor_budget: int | None = (
            int(_pol.slot_tensor_budget_bytes)
            if _pol.bounded_slots and _pol.slot_tensor_budget_bytes is not None
            else None
        )
        self._prefer_consolidated_delta: bool = bool(_pol.prefer_consolidated_delta)
        self._sealed_max_staleness_versions: int | None = (
            int(_pol.max_staleness_versions) if self._expert_lane_config is not None else None
        )
        self._sealed_max_staleness_seconds: float | None = (
            float(_pol.max_staleness_seconds) if self._expert_lane_config is not None else None
        )
        self._sealed_sample_k: int | None = (
            int(_pol.sample_k) if self._expert_lane_config is not None else None
        )
        self._sealed_fleet_size: int | None = _pol.sample_fleet_size
        # Single-step logged patch memo:
        # (wire_key, held_v, held_csum, tail_v, tail_csum, auth) -> cid
        # Bounded to 4096 entries; avoids repeated SQLite evl_rows + manifest JSON
        # parses when 1,000 learners pull the same fold.
        self._step_memo_lock = threading.Lock()
        self._step_memo: collections.OrderedDict[tuple, str] = collections.OrderedDict()
        # Bounded in-memory tensor window for _slots (the design record 20:50Z / F2).
        self._slot_tensor_lru: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._slot_tensor_bytes: int = 0
        self._slot_tensor_evictions: int = 0
        self._slot_tensor_reloads: int = 0
        self._unflushed_slot_keys: dict[str, int] = {}
        self._active_slot_pins: dict[str, int] = {}
        self._quarantined: dict[int, dict[str, object]] = {}
        self._on_quarantine = on_quarantine
        self._last_quarantine_retry_t: float = 0.0
        self._hydration_inflight_budget: int | None = _hydration_inflight_budget_bytes(
            self._slot_tensor_budget
        )
        self._hydration_cv = threading.Condition()
        self._hydration_inflight_bytes: int = 0
        self._hydration_inflight_peak_bytes: int = 0
        self._hydrating_keys: dict[str, threading.Event] = {}
        self._build_mem_local = threading.local()
        self._build_cv = threading.Condition()
        self._building_frames: set[tuple] = set()
        self._encode_slots = self._init_encode_slots()
        # Applier bookkeeping batch (per worker thread): marks, snapshot
        # rows, retention and the cursor land in ONE store transaction per
        # flush (evl_apply_bookkeeping). Unset (recovery, other threads) =
        # every op commits immediately, as before.
        self._bookkeeping = threading.local()
        # Ingest backpressure state (hysteresis, see apply_lagging).
        self._ingest_shedding = False

    def _init_encode_slots(self) -> threading.BoundedSemaphore | None:
        """Bound concurrent absolute/consolidation builds; cap proportionally when slot window is active."""
        raw_env = os.environ.get("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", "").strip()
        if raw_env != "":
            return _encode_slots()
        if self._slot_tensor_budget is not None:
            budget = int(self._hydration_inflight_budget or max(64 * 1024 * 1024, self._slot_tensor_budget))
            # Each build can hold ~64-84 MiB (clone + old_codes + scratch); cap so a 128-core host
            # does not spawn 64 concurrent builds (3-4 GiB spike) under bounded slot mode.
            mem_cap = max(2, min(8, budget // (64 * 1024 * 1024)))
            return threading.BoundedSemaphore(mem_cap)
        return _encode_slots()

    @contextlib.contextmanager
    def _reserve_build_memory(self, est_bytes: int):
        """Reserve ``est_bytes`` against the shared in-flight hydration/consolidation byte budget."""
        need = max(1, int(est_bytes))
        already = bool(getattr(self._build_mem_local, "reserved", False))
        if already:
            yield
            return
        with self._hydration_cv:
            budget = self._hydration_inflight_budget
            while (
                budget is not None
                and self._hydration_inflight_bytes > 0
                and self._hydration_inflight_bytes + need > budget
            ):
                self._bump("evl_hydration_inflight_waits")
                self._hydration_cv.wait(timeout=1.0)
            self._hydration_inflight_bytes += need
            if self._hydration_inflight_bytes > self._hydration_inflight_peak_bytes:
                self._hydration_inflight_peak_bytes = self._hydration_inflight_bytes
        self._build_mem_local.reserved = True
        try:
            yield
        finally:
            self._build_mem_local.reserved = False
            with self._hydration_cv:
                self._hydration_inflight_bytes = max(
                    0, self._hydration_inflight_bytes - need
                )
                self._hydration_cv.notify_all()

    # ------------------------------------------------------------ metrics --
    def _bump(self, name: str, value: float = 1.0) -> None:
        with self._metrics_lock:
            self._counters[name] = self._counters.get(name, 0.0) + float(value)
        if self._record_cb is not None:
            try:
                self._record_cb(name, float(value))
            except Exception:  # noqa: BLE001 - counters never raise
                pass

    def install_committed(self, publication: "PublicationReader", frame, *, signer_pubkey, expected_holder, install):
        """Dynamic EVL seam; no legacy bank materialization or replay authority."""
        from mesh.wire.status import DynError, DynStatus
        if publication.binding['run_id'] != self.run_id:
            raise DynError(DynStatus.WRONG_RUN)
        self._dyn_publication_enabled = True
        return publication.install(frame, signer_pubkey=signer_pubkey,
                                   expected_holder=expected_holder, install=install)

    def metrics(self) -> dict[str, float]:
        with self._metrics_lock:
            out = dict(self._counters)
        with self._lock:
            out["evl_keys_known"] = float(len(self._slots))
            out["evl_keys_gapped"] = float(len(self._parked))
            out["evl_slot_resident_keys"] = float(len(self._slot_tensor_lru))
            out["evl_slot_tensor_bytes"] = float(self._slot_tensor_bytes)
            out["evl_slot_pinned_keys"] = float(
                len(set(self._unflushed_slot_keys) | set(self._active_slot_pins))
            )
            out["evl_slot_pinned_total"] = float(
                sum(self._unflushed_slot_keys.values())
                + sum(self._active_slot_pins.values())
            )
            out["evl_quarantined_rows"] = float(len(self._quarantined))
        with self._hydration_cv:
            out["evl_hydration_inflight_bytes"] = float(self._hydration_inflight_bytes)
            out["evl_hydration_inflight_peak_bytes"] = float(self._hydration_inflight_peak_bytes)
            out["evl_parked_rows"] = float(
                sum(len(v) for v in self._parked.values())
            )
        with self._writer_cv:
            out["evl_queue_depth"] = float(len(self._writer_pending))
        out["evl_last_lsn"] = float(self._last_lsn)
        for w, cur in list(self._cursors.items()):
            out[f"evl_cursor_lag_{w}"] = float(max(0, self._last_lsn - int(cur)))
        with self._done_cv:
            out["evl_applied_lsn"] = float(self._applied_watermark)
        return out

    # ---------------------------------------------------------- lifecycle --
    def start(self) -> None:
        """Recover the bank from store rows, then start the applier."""
        _require_legacy_evl(authorized=getattr(self, '_legacy_expert_lane_authorized', False))
        with self._lock:
            if self._started:
                return
            _codec()  # loud failure on a torch-less host
            self._recover()
            self._started = True
        self._stop.clear()
        # Recovery replayed every stored row into the bank: cursors start
        # at the log's tail (a persisted cursor is only ever behind that).
        tail = int(self.store.evl_last_lsn(self.run_id) or 0)
        self._last_lsn = max(self._last_lsn, tail)
        for w in range(self._workers):
            self._cursors[w] = tail
            self.store.evl_set_cursor(self.run_id, w, tail)
        with self._done_cv:
            self._applied_watermark = tail
        self._writer_thread = _mesh_threads.Thread(
            target=self._writer_loop, name=f"evl-writer-{self.run_id}", daemon=True,
        )
        self._writer_thread.start()
        self._worker_threads = []
        for w in range(self._workers):
            t = _mesh_threads.Thread(
                target=self._worker_loop, args=(w,),
                name=f"evl-applier-{self.run_id}-{w}", daemon=True,
            )
            t.start()
            self._worker_threads.append(t)

    def pause(self) -> None:
        """Hold the appliers (ingest keeps landing durably)."""
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self._wake.set()

    def close(self) -> None:
        self._stop.set()
        with self._writer_cv:
            self._writer_cv.notify_all()
        self._wake.set()
        self._paused.clear()
        writer = self._writer_thread
        if writer is not None:
            writer.join(timeout=5.0)
        for t in self._worker_threads:
            t.join(timeout=5.0)
        self._writer_thread = None
        self._worker_threads = []
        with self._lock:
            self._started = False

    # ------------------------------------------------------------- ingest --
    def apply_lagging(self) -> bool:
        """True while the applier is too far behind the log to take new
        ingest (b134 relay_d: apply at 0.65x of arrivals after a genesis
        burst, never recovered). Enters above ``_ingest_max_lag()`` rows
        of lag, leaves at or below half of it."""
        bound = _ingest_max_lag()
        if bound <= 0:
            self._ingest_shedding = False
            return False
        with self._done_cv:
            lag = int(self._last_lsn) - int(self._applied_watermark)
        if self._ingest_shedding:
            if lag <= bound // 2:
                self._ingest_shedding = False
                self._bump("evl_ingest_resumed")
        elif lag > bound:
            self._ingest_shedding = True
            self._bump("evl_ingest_shed_started")
        return self._ingest_shedding

    def append(
        self, frame: bytes, *, composer_id: int, now: float | None = None,
        backpressure: bool = True,
    ) -> tuple[bool, LogEntry | None, str]:
        """Log one owner publication. Torch-free. Returns
        (appended, entry, reason) with reason in {"appended", "duplicate",
        "unparseable", "run_mismatch", "term_regression", "ingest_busy",
        "commit_timeout"}; ``entry`` is the new row, or the standing row
        for a duplicate. ``ingest_busy`` (applier too far behind, see
        apply_lagging) is TRANSIENT on every publisher: owners retry with
        backoff (outage.TRANSIENT_NACK_MARKERS), relay forwards requeue in
        the outbox. ``backpressure=False`` admits regardless (passive
        mailbox-lane ingest, which has no retry)."""
        _require_legacy_evl(authorized=getattr(self, '_legacy_expert_lane_authorized', False))
        if not self._started:
            raise RuntimeError("ExpertVersionLog.append() before start()")
        if backpressure and self.apply_lagging():
            self._bump("evl_ingest_busy")
            return False, None, "ingest_busy"
        raw = bytes(frame)
        fields = keyframe_head_fields_from_frame(raw, verify_nested_decode=False)
        if fields is None:
            self._bump("evl_refused")
            return False, None, "unparseable"
        manifest = _parse_manifest(raw)
        if manifest is None:
            self._bump("evl_refused")
            return False, None, "unparseable"
        if manifest.run_id != self.run_id:
            self._bump("evl_refused")
            return False, None, "run_mismatch"
        wire_key = manifest.key.wire_key
        offered = (int(manifest.membership_epoch), int(manifest.writer_term))
        stamp = time.time() if now is None else float(now)
        # Blob write outside every lock (content-addressed, idempotent);
        # evl_append restores it under the store lock if a concurrent
        # collect raced us (restore-before-commit).
        cid = self.store.blobs.put(raw)
        row_fields = {
            "wire_key": wire_key,
            "kind": str(manifest.kind),
            "base_version": int(manifest.base_version),
            "new_version": int(manifest.new_version),
            "base_checksum": str(manifest.base_checksum),
            "new_checksum": str(manifest.new_checksum),
            "writer_term": int(manifest.writer_term),
            "membership_epoch": int(manifest.membership_epoch),
            "update_id": str(manifest.update_id),
        }
        pending = _PendingAppend(
            fields=row_fields, cid=cid, nbytes=len(raw), stored_at=stamp,
            payload=raw, offered=offered,
        )
        with self._writer_cv:
            self._writer_pending.append(pending)
            self._writer_cv.notify()
        try:
            timeout = float(os.environ.get("MESH_EVL_APPEND_TIMEOUT_S", "30") or 30)
        except ValueError:
            timeout = 30.0
        if not pending.done.wait(timeout=timeout):
            # The row may still land (the writer is only slow): the owner's
            # retry dedupes by cid. Never park a handler thread for longer.
            self._bump("evl_append_timeouts")
            return False, None, "commit_timeout"
        if pending.result is None:
            self._bump("evl_refused")
            return False, None, str(pending.reason or "error")
        verdict, value = pending.result
        if verdict == "term_regression":
            self._bump("evl_refused")
            self.store.evl_collect({cid})
            return False, None, "term_regression"
        if verdict == "equivocation":
            self._bump("evl_equivocations")
            if str(value["cid"]) != cid:
                self.store.evl_collect({cid})
            logger.error(
                "EVL identity equivocation %s/%s v%s update %s: standing cid "
                "%s, offered %s (refused)",
                self.run_id, wire_key, manifest.new_version,
                manifest.update_id, value["cid"], cid,
            )
            return False, _entry_from_row(value), "equivocation"
        if verdict == "duplicate":
            self._bump("evl_duplicates")
            if str(value["cid"]) != cid:
                self.store.evl_collect({cid})
            return False, _entry_from_row(value), "duplicate"
        lsn = int(value)
        entry = LogEntry(
            lsn=lsn, run_id=self.run_id, wire_key=wire_key,
            kind=str(manifest.kind),
            base_version=int(manifest.base_version),
            new_version=int(manifest.new_version),
            base_checksum=str(manifest.base_checksum),
            new_checksum=str(manifest.new_checksum),
            writer_term=int(manifest.writer_term),
            membership_epoch=int(manifest.membership_epoch),
            cid=cid, nbytes=len(raw), update_id=str(manifest.update_id),
            stored_at=stamp,
        )
        return True, entry, "appended"

    def append_many(
        self, frames: Iterable[bytes], *, composer_id: int,
        backpressure: bool = True,
    ) -> list[tuple[bool, LogEntry | None, str]]:
        """All-or-nothing under backpressure: a publication is refused
        whole, never split (PublishState acks a partly appended batch)."""
        frames = list(frames)
        if backpressure and frames and self.apply_lagging():
            self._bump("evl_ingest_busy", float(len(frames)))
            return [(False, None, "ingest_busy")] * len(frames)
        return [
            self.append(f, composer_id=composer_id, backpressure=False)
            for f in frames
        ]

    # ------------------------------------------------------------ queries --
    def root(self) -> str:
        with self._lock:
            if self._root_cache is None:
                self._root_cache = compute_state_root(
                    self.run_id,
                    [
                        (key, slot.version, slot.checksum)
                        for key, slot in self._slots.items()
                    ],
                )
            return self._root_cache

    def tail(self) -> dict[str, tuple[int, str]]:
        with self._lock:
            return {
                key: (int(slot.version), str(slot.checksum))
                for key, slot in self._slots.items()
            }

    def keys_known(self) -> int:
        with self._lock:
            return len(self._slots)

    def gapped_keys(self) -> list[str]:
        with self._lock:
            return sorted(self._parked)

    def last_lsn(self) -> int:
        return int(self._last_lsn)

    def applied_lsn(self) -> int:
        """The applier watermark: every row at or below it is processed."""
        with self._done_cv:
            return int(self._applied_watermark)

    def wait_applied(self, lsn: int, timeout_s: float) -> bool:
        """Block until the applier has PROCESSED ``lsn`` (installed, parked
        behind a gap, or dropped as stale)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._done_cv:
            while self._applied_watermark < int(lsn):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._done_cv.wait(timeout=min(remaining, 0.5))
            return True

    # ------------------------------------------------------------ applier --
    def _writer_loop(self) -> None:
        try:
            commit_ms = float(os.environ.get("MESH_EVL_COMMIT_MS", "25") or 25)
            commit_rows = int(os.environ.get("MESH_EVL_COMMIT_ROWS", "256") or 256)
        except ValueError:
            commit_ms, commit_rows = 25.0, 256
        while not self._stop.is_set():
            with self._writer_cv:
                while not self._writer_pending and not self._stop.is_set():
                    self._writer_cv.wait(timeout=0.5)
                if self._stop.is_set() and not self._writer_pending:
                    return
                deadline = time.monotonic() + commit_ms / 1000.0
                while (
                    len(self._writer_pending) < commit_rows
                    and not self._stop.is_set()
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._writer_cv.wait(timeout=remaining)
                batch = []
                while self._writer_pending and len(batch) < commit_rows:
                    batch.append(self._writer_pending.popleft())
            try:
                self._commit_batch(batch)
            except Exception as exc:  # noqa: BLE001 - never lose the waiters
                logger.exception("EVL group commit failed (%d rows)", len(batch))
                self._bump("evl_commit_failures")
                for item in batch:
                    if item.result is None and not item.done.is_set():
                        item.reason = f"commit_failed:{exc!r}"[:120]
                        item.done.set()

    def _commit_batch(self, batch: list) -> None:
        """Term checks against the in-memory admission map (in batch
        order), then ONE store transaction, then admission updates,
        journal notifies and waiter signals."""
        with self._ingest_lock:
            to_store = []
            for item in batch:
                standing = self._admit.get(item.fields["wire_key"])
                if standing is not None and item.offered < standing:
                    item.result = ("term_regression", None)
                    continue
                to_store.append(item)
            results = self.store.evl_append_batch(
                self.run_id,
                [
                    {"fields": it.fields, "cid": it.cid, "nbytes": it.nbytes,
                     "stored_at": it.stored_at, "payload": it.payload}
                    for it in to_store
                ],
            ) if to_store else []
            appended = []
            for item, (verdict, value) in zip(to_store, results):
                item.result = (verdict, value)
                if verdict == "appended":
                    key = item.fields["wire_key"]
                    standing = self._admit.get(key)
                    self._admit[key] = (
                        max(standing, item.offered) if standing is not None else item.offered
                    )
                    self._last_lsn = max(self._last_lsn, int(value))
                    if item.cid and item.payload:
                        self._frame_cache.put(str(item.cid), bytes(item.payload))
                    appended.append(item)
        for item in appended:
            self._bump("evl_appended")
            tap = getattr(self.store, "journal_tap", None)
            synthetic = str(item.fields["update_id"]).startswith("evl-")
            if self._journal and tap is not None and not synthetic:
                outer_kind = (
                    "state_keyframe" if str(item.fields["kind"]) == "keyframe" else "state"
                )
                try:
                    tap.notify_mail(
                        self.run_id, EVL_JOURNAL_CID, int(item.result[1]), outer_kind,
                        item.cid, item.nbytes, item.payload,
                    )
                except Exception:  # noqa: BLE001 - observe-only tap
                    logger.exception("EVL journal notify failed (ignored)")
        for item in batch:
            item.done.set()
        if appended:
            self._wake.set()

    def _worker_loop(self, worker: int) -> None:
        cursor = int(self._cursors.get(worker, 0))
        batch_limit = int(os.environ.get("MESH_EVL_APPLIER_BATCH", "512") or 512)
        try:
            flush_ops = int(os.environ.get("MESH_EVL_APPLIER_FLUSH_OPS", "256") or 256)
            flush_s = float(os.environ.get("MESH_EVL_APPLIER_FLUSH_MS", "50") or 50) / 1000.0
        except ValueError:
            flush_ops, flush_s = 256, 0.05
        self._bookkeeping.ops = []
        self._bookkeeping.marks = set()
        self._bookkeeping.keys = {}
        try:
            self._worker_loop_body(worker, cursor, batch_limit, flush_ops, flush_s)
        finally:
            bkeys = getattr(self._bookkeeping, "keys", None)
            if bkeys:
                with self._lock:
                    for k, batch_cnt in list(bkeys.items()):
                        cnt = self._unflushed_slot_keys.get(k, 0)
                        new_cnt = cnt - int(batch_cnt)
                        if new_cnt <= 0:
                            self._unflushed_slot_keys.pop(k, None)
                        else:
                            self._unflushed_slot_keys[k] = new_cnt
                    self._evict_slot_tensors_locked()
                bkeys.clear()

    def _worker_loop_body(
        self, worker: int, cursor: int, batch_limit: int, flush_ops: int, flush_s: float,
    ) -> None:
        while not self._stop.is_set():
            if self._paused.is_set():
                self._wake.wait(timeout=0.25)
                self._wake.clear()
                continue
            with self._ingest_lock:
                committed = int(self._last_lsn)   # every row <= this is durable
            try:
                # Only this worker's keys (b134 relay_d: every worker read
                # every row and discarded 3/4 of them).
                rows = self.store.evl_rows_after(
                    self.run_id, cursor, limit=batch_limit,
                    partition=(worker, self._workers),
                )
            except Exception:  # noqa: BLE001 - store hiccup: retry
                logger.exception("EVL applier %d read failed", worker)
                self._wake.wait(timeout=0.5)
                continue
            if not rows:
                if cursor < committed:
                    # Rows between cursor and the committed tail were
                    # DROPPED (refused at apply) or belong to other
                    # workers: nothing to read, but the cursor must still
                    # pass them or the watermark stalls.
                    cursor = committed
                    self._bookkeeping.ops.append(("cursor", worker, cursor))
                if self._bookkeeping.ops:
                    # Also retries a failed op held back by the last flush.
                    self._flush_bookkeeping()
                if worker == 0 and self._quarantined:
                    try:
                        self.retry_quarantined(force=False)
                    except Exception:  # noqa: BLE001
                        logger.exception("EVL quarantine retry failed for %s", self.run_id)
                self._wake.wait(timeout=0.25)
                self._wake.clear()
                continue
            flush_due = time.monotonic() + flush_s
            for row in rows:
                if self._stop.is_set():
                    # Installed rows keep their marks (the per-row commits
                    # never left any pending); the cursor stays behind.
                    self._flush_bookkeeping()
                    return
                entry = _entry_from_row(row)
                try:
                    self._process(entry)
                except Exception:  # noqa: BLE001 - one bad frame never stops the lane
                    self._bump("evl_apply_failures")
                    logger.exception(
                        "EVL apply failed for %s lsn %s", self.run_id, entry.lsn
                    )
                cursor = int(row["lsn"])
                if (
                    len(self._bookkeeping.ops) >= flush_ops
                    or time.monotonic() >= flush_due
                ):
                    self._flush_bookkeeping()
                    flush_due = time.monotonic() + flush_s
            if len(rows) < batch_limit and cursor < committed:
                cursor = committed   # a short page = everything durable was read
            # The cursor rides in the same transaction as the marks it
            # covers; the in-memory cursor and the watermark move only
            # when that op commits (_flush_bookkeeping), never past an op
            # that failed.
            self._bookkeeping.ops.append(("cursor", worker, cursor))
            self._flush_bookkeeping()

    def _book(self, op: tuple) -> None:
        """Queue one bookkeeping op on this applier worker's batch, or
        commit it now outside a worker (recovery, direct callers)."""
        ops = getattr(self._bookkeeping, "ops", None)
        if ops is None:
            released = self._bookkeeping_op_now(op)
            if released:
                self.store.evl_collect(released)
            return
        ops.append(op)
        if op[0] == "applied":
            self._bookkeeping.marks.add(int(op[1]))

    def _bookkeeping_op_now(self, op: tuple) -> set[str]:
        """One op through the per-op store calls (the pre-batch path)."""
        kind = op[0]
        if kind == "applied":
            self.store.evl_mark_applied(int(op[1]))
        elif kind == "snapshot":
            _kind, key, version, checksum, cid, nbytes, now, payload = op
            self.store.evl_put_snapshot(
                self.run_id, key, version, checksum, cid, nbytes, now,
                payload=payload,
            )
        elif kind == "retain":
            # Keep the newest ``retain_n`` snapshots, drop log rows BELOW
            # the oldest retained snapshot and cache rows to an older tail.
            # The row at the oldest snapshot's own version stays so a
            # retried publication inside the window still dedupes.
            _kind, key, retain_n, tail_version = op
            snapshots = self.store.evl_snapshots(self.run_id, key)
            keep = [int(x["version"]) for x in snapshots[: int(retain_n)]]
            if keep:
                return self.store.evl_prune(
                    self.run_id, key, keep_snapshot_versions=keep,
                    drop_log_below=keep[-1], drop_cache_below=int(tail_version),
                )
        elif kind == "cursor":
            self.store.evl_set_cursor(self.run_id, int(op[1]), int(op[2]))
        return set()

    def _flush_bookkeeping(self) -> bool:
        """Commit this worker's pending ops, in order. On a batch failure
        the ops are retried one commit each; the first op that still fails
        and EVERY op after it (the page's cursor op is last) stay pending
        for the next flush, so neither the persisted cursor nor the
        watermark ever passes failed bookkeeping. Returns True when
        nothing is left pending."""
        ops = self._bookkeeping.ops
        if not ops:
            return True
        remaining: list = []
        try:
            released = self.store.evl_apply_bookkeeping(self.run_id, ops)
            done = ops
            self._bump("evl_bookkeeping_flushes")
        except Exception:  # noqa: BLE001 - e.g. a checkpoint hold on snapshots
            # Nothing of the batch committed. Fall back to one commit per
            # op, in order, stopping at the first op that still fails.
            self._bump("evl_bookkeeping_batch_failures")
            logger.warning(
                "EVL bookkeeping batch of %d ops failed; applying per op",
                len(ops), exc_info=True,
            )
            released = set()
            done = []
            for i, op in enumerate(ops):
                try:
                    released |= self._bookkeeping_op_now(op)
                except Exception:  # noqa: BLE001
                    self._bump("evl_bookkeeping_op_failures")
                    logger.exception(
                        "EVL bookkeeping op %s failed; %d op(s) held for retry",
                        op[:2], len(ops) - i,
                    )
                    remaining = ops[i:]
                    break
                done.append(op)
        self._bookkeeping.ops = remaining
        self._bookkeeping.marks = {
            int(op[1]) for op in remaining if op[0] == "applied"
        }
        advanced = False
        for op in done:
            if op[0] == "cursor":
                self._cursors[int(op[1])] = int(op[2])
                advanced = True
        if advanced:
            self._mark_processed(min(self._cursors.values()))
        if released:
            self.store.evl_collect(released)
        flushed_keys = getattr(self._bookkeeping, "keys", None)
        if flushed_keys and not remaining:
            with self._lock:
                for k, batch_cnt in list(flushed_keys.items()):
                    cnt = self._unflushed_slot_keys.get(k, 0)
                    new_cnt = cnt - int(batch_cnt)
                    if new_cnt != 0:
                        self._bump("evl_slot_pin_invariant_violations")
                        logger.error(
                            "EVL slot pin accounting mismatch on flush for %s/%s: "
                            "tracked=%d released=%d",
                            self.run_id, k, cnt, batch_cnt,
                        )
                    if new_cnt <= 0:
                        self._unflushed_slot_keys.pop(k, None)
                    else:
                        self._unflushed_slot_keys[k] = new_cnt
                self._evict_slot_tensors_locked()
            flushed_keys.clear()
        return not remaining

    @contextlib.contextmanager
    def _pin_slot(self, key: str):
        """Pin ``key`` against tensor eviction for the duration of a read/decode."""
        with self._lock:
            self._active_slot_pins[key] = self._active_slot_pins.get(key, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                cnt = self._active_slot_pins.get(key, 0)
                if cnt <= 1:
                    self._active_slot_pins.pop(key, None)
                    self._evict_slot_tensors_locked()
                else:
                    self._active_slot_pins[key] = cnt - 1

    def _quarantine_row(
        self, entry: LogEntry, reason: str, exc: Exception | None = None,
    ) -> None:
        """Quarantine an unreadable or undecodable log row without deleting it from durable storage.

        Persists the quarantine record to SQLite so it survives restarts and is observable
        by the health watcher, and fires ``_on_quarantine`` so the relay raises an owner
        repair request and alarm.
        """
        with self._lock:
            prev = self._quarantined.get(int(entry.lsn))
            retry_cnt = int(prev.get("retry_count", 0)) if prev else 0
            last_retry = float(prev.get("last_retry_at", 0.0)) if prev else 0.0
            record = {
                "lsn": int(entry.lsn),
                "wire_key": str(entry.wire_key),
                "kind": str(entry.kind),
                "base_version": int(entry.base_version),
                "new_version": int(entry.new_version),
                "cid": str(entry.cid),
                "reason": str(reason),
                "error": str(exc) if exc is not None else "",
                "quarantined_at": float(prev["quarantined_at"]) if prev else time.time(),
                "retry_count": retry_cnt,
                "last_retry_at": last_retry,
            }
            self._quarantined[int(entry.lsn)] = record
        persist = getattr(self.store, "evl_quarantine_put", None)
        if callable(persist):
            try:
                persist(self.run_id, record)
            except Exception:  # noqa: BLE001 - persistence hiccup never drops in-memory record
                logger.exception("EVL quarantine persist failed for lsn %s", entry.lsn)
        self._bump("evl_rows_quarantined")
        logger.error(
            "EVL ALARM row quarantined (retained in log, never deleted): "
            "run=%s key=%s kind=%s v%s->v%s lsn=%s cid=%s reason=%s err=%s",
            self.run_id, entry.wire_key, entry.kind, entry.base_version,
            entry.new_version, entry.lsn, entry.cid, reason, exc,
        )
        cb = getattr(self, "_on_quarantine", None)
        if cb is not None:
            try:
                cb(self.run_id, record)
            except Exception:  # noqa: BLE001 - alarm hook must never break applier
                logger.exception("EVL quarantine hook failed for lsn %s", entry.lsn)

    def _clear_quarantined_for_key(self, key: str, max_version: int) -> int:
        """Clear quarantined rows for ``key`` at or below ``max_version`` once healed/superseded."""
        cleared_lsns: list[int] = []
        with self._lock:
            for lsn, rec in list(self._quarantined.items()):
                if str(rec.get("wire_key")) == str(key) and int(rec.get("new_version", 0)) <= int(max_version):
                    self._quarantined.pop(lsn, None)
                    cleared_lsns.append(int(lsn))
        delete_fn = getattr(self.store, "evl_quarantine_delete", None)
        if callable(delete_fn):
            for lsn in cleared_lsns:
                try:
                    delete_fn(self.run_id, lsn)
                except Exception:  # noqa: BLE001
                    logger.exception("EVL quarantine delete failed for lsn %s", lsn)
        return len(cleared_lsns)

    def retry_quarantined(self, *, force: bool = False) -> int:
        """Retry persisted/in-memory quarantined rows without requiring a relay restart.

        Returns the number of quarantined rows healed or superseded.
        """
        try:
            interval_s = max(
                0.1, float(os.environ.get("MESH_EVL_QUARANTINE_RETRY_S", "30") or 30.0)
            )
        except ValueError:
            interval_s = 30.0
        now = time.time()
        if not force and (now - self._last_quarantine_retry_t) < interval_s:
            return 0
        self._last_quarantine_retry_t = now
        with self._lock:
            items = list(self._quarantined.items())
        if not items:
            return 0
        healed = 0
        delete_fn = getattr(self.store, "evl_quarantine_delete", None)
        bump_fn = getattr(self.store, "evl_quarantine_bump_retry", None)
        for lsn, rec in items:
            last_attempt = max(
                float(rec.get("last_retry_at", 0.0) or 0.0),
                float(rec.get("quarantined_at", 0.0) or 0.0),
            )
            if not force and (now - last_attempt) < interval_s:
                continue
            wk = str(rec.get("wire_key", ""))
            new_v = int(rec.get("new_version", 0))
            with self._lock:
                slot = self._slots.get(wk)
                if slot is not None and int(slot.version) >= new_v:
                    self._quarantined.pop(lsn, None)
                    if callable(delete_fn):
                        try:
                            delete_fn(self.run_id, int(lsn))
                        except Exception:  # noqa: BLE001
                            pass
                    self._bump("evl_quarantine_superseded")
                    healed += 1
                    continue
            row = self.store.evl_row(int(lsn))
            if row is None:
                with self._lock:
                    self._quarantined.pop(lsn, None)
                if callable(delete_fn):
                    try:
                        delete_fn(self.run_id, int(lsn))
                    except Exception:  # noqa: BLE001
                        pass
                healed += 1
                continue
            entry = _entry_from_row(row)
            try:
                frame = self.store.blobs.get(entry.cid)
            except (OSError, CorruptBlob):
                with self._lock:
                    if lsn in self._quarantined:
                        self._quarantined[lsn]["retry_count"] = int(self._quarantined[lsn].get("retry_count", 0)) + 1
                        self._quarantined[lsn]["last_retry_at"] = now
                if callable(bump_fn):
                    try:
                        bump_fn(self.run_id, int(lsn), now)
                    except Exception:  # noqa: BLE001
                        pass
                continue
            installed = self._install_entry(entry, frame)
            if installed:
                with self._lock:
                    self._quarantined.pop(lsn, None)
                if callable(delete_fn):
                    try:
                        delete_fn(self.run_id, int(lsn))
                    except Exception:  # noqa: BLE001
                        pass
                self._bump("evl_quarantine_healed")
                healed += 1
            else:
                with self._lock:
                    if lsn in self._quarantined:
                        self._quarantined[lsn]["retry_count"] = int(self._quarantined[lsn].get("retry_count", 0)) + 1
                        self._quarantined[lsn]["last_retry_at"] = now
                if callable(bump_fn):
                    try:
                        bump_fn(self.run_id, int(lsn), now)
                    except Exception:  # noqa: BLE001
                        pass
        return healed

    def quarantined_rows(self) -> list[dict[str, object]]:
        """Return snapshots of all quarantined log rows for alerting/inspection."""
        with self._lock:
            return [dict(v) for v in self._quarantined.values()]

    def check_slot_pins_idle(self) -> bool:
        """Invariant check: all slot pins return to zero when the applier is idle."""
        with self._lock:
            unflushed = dict(self._unflushed_slot_keys)
            active = dict(self._active_slot_pins)
        if not unflushed and not active:
            return True
        self._bump("evl_slot_pin_invariant_violations")
        logger.error(
            "EVL slot pin invariant violated while idle for %s: unflushed=%s active=%s",
            self.run_id, unflushed, active,
        )
        return False

    def slot_memory_stats(self) -> dict[str, int | None]:
        """Current EVL slot residency statistics (the design record 20:50Z / REVIEW_relaymem F2)."""
        with self._lock:
            pinned_keys = len(set(self._unflushed_slot_keys) | set(self._active_slot_pins))
            pinned_total = (
                sum(self._unflushed_slot_keys.values())
                + sum(self._active_slot_pins.values())
            )
            stats = {
                "keys": len(self._slots),
                "resident_keys": len(self._slot_tensor_lru),
                "resident_bytes": int(self._slot_tensor_bytes),
                "budget_bytes": self._slot_tensor_budget,
                "evictions": int(self._slot_tensor_evictions),
                "reloads": int(self._slot_tensor_reloads),
                "pinned_keys": pinned_keys,
                "pinned_total": int(pinned_total),
            }
        with self._hydration_cv:
            stats["hydration_inflight_bytes"] = int(self._hydration_inflight_bytes)
            stats["hydration_inflight_peak_bytes"] = int(self._hydration_inflight_peak_bytes)
            stats["hydration_inflight_budget_bytes"] = self._hydration_inflight_budget
        return stats

    def _track_slot_resident_locked(self, key: str, slot: _Slot) -> None:
        old = self._slot_tensor_lru.pop(key, None)
        if old is not None:
            self._slot_tensor_bytes = max(0, self._slot_tensor_bytes - old)
        if slot.tensors_loaded():
            nbytes = slot.tensor_bytes()
            self._slot_tensor_lru[key] = nbytes
            self._slot_tensor_lru.move_to_end(key)
            self._slot_tensor_bytes += nbytes

    def _evict_slot_tensors_locked(self, *, pin_keys: set[str] | None = None) -> int:
        budget = self._slot_tensor_budget
        if budget is None:
            return 0
        pinned = pin_keys or set()
        evicted = 0
        while self._slot_tensor_bytes > budget and self._slot_tensor_lru:
            victim = None
            for cand in self._slot_tensor_lru:
                if (
                    cand in pinned
                    or self._unflushed_slot_keys.get(cand, 0) > 0
                    or self._active_slot_pins.get(cand, 0) > 0
                ):
                    continue
                victim = cand
                break
            if victim is None:
                break
            old_b = self._slot_tensor_lru.pop(victim, 0)
            self._slot_tensor_bytes = max(0, self._slot_tensor_bytes - old_b)
            v_slot = self._slots.get(victim)
            if v_slot is not None:
                v_slot.evict_tensors()
            self._slot_tensor_evictions += 1
            evicted += 1
            self._bump("evl_slot_tensor_evictions")
        return evicted

    def _reconstruct_slot_tensors(
        self, key: str, target_version: int, target_checksum: str,
    ):
        """Reconstruct ``(codes, alphas, carry, contribution_sequences)`` from durable disk snapshot + patches."""
        torch, decode, _encode = _codec()
        snapshots = self.store.evl_snapshots(self.run_id, key)
        base = next(
            (s for s in snapshots if int(s["version"]) <= int(target_version)), None
        )
        if base is None:
            return None
        loaded = self._decode_snapshot(base)
        if loaded is None:
            return None
        artifact, decoded = loaded
        cur_version = int(artifact.manifest.new_version)
        cur_checksum = str(decoded.state_checksum)
        codes = decoded.codes.contiguous()
        alphas = decoded.alphas.contiguous()
        carry = decoded.carry.contiguous()
        contrib = decoded.contribution_sequences.contiguous()
        if cur_version < int(target_version):
            rows = self.store.evl_rows(
                self.run_id, wire_key=key, min_version=cur_version,
            )
            for row in rows:
                if int(row["new_version"]) > int(target_version):
                    break
                if cur_version == int(target_version):
                    break
                if str(row["cid"]) == str(base["cid"]):
                    continue
                try:
                    if row["kind"] == "keyframe":
                        if int(row["new_version"]) < cur_version:
                            continue
                        frame = self.store.blobs.get(row["cid"])
                        art = ExpertStateArtifact.from_bytes(frame)
                        dec = decode(
                            art.payload, torch.empty(0, dtype=torch.int8),
                            expected_kind="keyframe", expected_base_version=-1,
                            expected_new_version=int(row["new_version"]),
                            expected_state_checksum=str(row["new_checksum"]),
                            device="cpu",
                        )
                    else:
                        if (
                            int(row["base_version"]) != cur_version
                            or str(row["base_checksum"]) != cur_checksum
                        ):
                            continue
                        frame = self.store.blobs.get(row["cid"])
                        art = ExpertStateArtifact.from_bytes(frame)
                        dec = decode(
                            art.payload, codes, expected_kind="patch",
                            expected_base_version=cur_version,
                            expected_new_version=int(row["new_version"]),
                            expected_state_checksum=str(row["new_checksum"]),
                            device="cpu",
                        )
                except Exception as exc:  # noqa: BLE001
                    self._bump("evl_apply_failures")
                    logger.error(
                        "EVL hydrate %s/%s row lsn %s unusable: %s",
                        self.run_id, key, row["lsn"], exc,
                    )
                    return None
                codes = dec.codes.contiguous()
                alphas = dec.alphas.contiguous()
                carry = dec.carry.contiguous()
                contrib = dec.contribution_sequences.contiguous()
                cur_version = int(row["new_version"])
                cur_checksum = str(dec.state_checksum)
        if cur_version != int(target_version) or cur_checksum != str(target_checksum):
            return None
        return codes, alphas, carry, contrib

    def _hydrate_slot(self, key: str, *, clone: bool = False) -> _Slot | None:
        """Ensure ``key``'s slot has resident tensors (reloading from disk if evicted).

        Enforces per-key single-flight (coalescing concurrent readers for the same key)
        and byte-bounded in-flight hydration admission (``MESH_EVL_HYDRATION_INFLIGHT_BYTES``).
        """
        for _ in range(5):
            with self._lock:
                slot = self._slots.get(key)
                if slot is None:
                    return None
                if slot.tensors_loaded():
                    if key in self._slot_tensor_lru:
                        self._slot_tensor_lru.move_to_end(key)
                    return slot.clone() if clone else slot
                target_version = int(slot.version)
                target_checksum = str(slot.checksum)
                # Account for both reconstructed codes and decode temporary buffer (~2x code_numel).
                est_bytes = max(
                    1,
                    int(slot.code_numel) * 2
                    + int(slot.alpha_numel) * 4
                    + int(slot.carry_numel) * 4
                    + int(slot.contributor_numel) * 8,
                )

            # Single-flight + byte-bounded admission for disk reconstruction.
            coalesced = False
            already_reserved = bool(getattr(self._build_mem_local, "reserved", False))
            charged = 0
            with self._hydration_cv:
                while key in self._hydrating_keys:
                    coalesced = True
                    self._hydration_cv.wait(timeout=1.0)
                if coalesced:
                    self._bump("evl_hydration_singleflight_coalesced")
                    continue
                # Re-check after waiting: another thread may have just hydrated it.
                with self._lock:
                    cur_chk = self._slots.get(key)
                    if cur_chk is None:
                        return None
                    if cur_chk.tensors_loaded():
                        if key in self._slot_tensor_lru:
                            self._slot_tensor_lru.move_to_end(key)
                        return cur_chk.clone() if clone else cur_chk
                budget = self._hydration_inflight_budget
                while (
                    not already_reserved
                    and budget is not None
                    and self._hydration_inflight_bytes > 0
                    and self._hydration_inflight_bytes + est_bytes > budget
                ):
                    self._bump("evl_hydration_inflight_waits")
                    self._hydration_cv.wait(timeout=1.0)
                    # Check if key became in-flight from another waiter while we waited.
                    if key in self._hydrating_keys:
                        coalesced = True
                        break
                if coalesced:
                    self._bump("evl_hydration_singleflight_coalesced")
                    continue
                self._hydrating_keys[key] = threading.Event()
                if not already_reserved:
                    charged = est_bytes
                    self._hydration_inflight_bytes += charged
                    if self._hydration_inflight_bytes > self._hydration_inflight_peak_bytes:
                        self._hydration_inflight_peak_bytes = self._hydration_inflight_bytes

            try:
                rebuilt = self._reconstruct_slot_tensors(key, target_version, target_checksum)
                if rebuilt is None:
                    return None
                codes, alphas, carry, contrib = rebuilt
                with self._lock:
                    cur = self._slots.get(key)
                    if cur is None:
                        return None
                    if cur.tensors_loaded():
                        if key in self._slot_tensor_lru:
                            self._slot_tensor_lru.move_to_end(key)
                        return cur.clone() if clone else cur
                    if int(cur.version) == target_version and str(cur.checksum) == target_checksum:
                        cur.codes = codes
                        cur.alphas = alphas
                        cur.carry = carry
                        cur.contribution_sequences = contrib
                        self._track_slot_resident_locked(key, cur)
                        self._slot_tensor_reloads += 1
                        self._bump("evl_slot_tensor_reloads")
                        out = cur.clone() if clone else cur
                        self._evict_slot_tensors_locked(pin_keys={key})
                        return out
            finally:
                with self._hydration_cv:
                    if charged > 0:
                        self._hydration_inflight_bytes = max(
                            0, self._hydration_inflight_bytes - charged
                        )
                    ev = self._hydrating_keys.pop(key, None)
                    if ev is not None:
                        ev.set()
                    self._hydration_cv.notify_all()
        return None

    def _mark_processed(self, lsn: int) -> None:
        with self._done_cv:
            if int(lsn) > self._applied_watermark:
                self._applied_watermark = int(lsn)
            self._done_cv.notify_all()

    def _process_lsn_sync(self, lsn: int) -> None:  # pragma: no cover - debug aid
        row = self.store.evl_row(int(lsn))
        if row is not None:
            self._process(_entry_from_row(row))

    def _read_blob_with_transient_retry(self, entry: LogEntry) -> bytes | None:
        """Read ``entry.cid`` retrying transient OSErrors; NEVER deletes rows on error."""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return self.store.blobs.get(entry.cid)
            except FileNotFoundError as exc:
                self._bump("evl_apply_failures")
                self._bump("evl_rows_unusable_blob")
                self._quarantine_row(entry, "blob_missing", exc)
                return None
            except CorruptBlob as exc:
                self._bump("evl_apply_failures")
                self._bump("evl_rows_unusable_blob")
                self._quarantine_row(entry, "blob_corrupt", exc)
                return None
            except OSError as exc:
                last_exc = exc
                if attempt < 2:
                    self._bump("evl_blob_io_retries")
                    time.sleep(0.02 * (attempt + 1))
        self._bump("evl_apply_failures")
        self._bump("evl_rows_unusable_blob")
        self._quarantine_row(entry, "transient_blob_io_error", last_exc)
        return None

    def _process(self, entry: LogEntry) -> None:
        frame = self._read_blob_with_transient_retry(entry)
        if frame is None:
            return
        self._install_entry(entry, frame)

    def _drop_rows(self, lsns) -> None:
        cids = self.store.evl_drop_rows(self.run_id, list(lsns))
        if cids:
            self.store.evl_collect(cids)

    def _row_applied(self, lsn: int) -> bool:
        if int(lsn) in getattr(self._bookkeeping, "marks", ()):
            return True   # applied in this worker's unflushed batch
        row = self.store.evl_row(int(lsn))
        return bool(row and int(row.get("applied", 0)))

    def _install_entry(
        self, entry: LogEntry, frame: bytes | None = None, *,
        retry_parked: bool = True,
    ) -> bool:
        """Apply one logged frame to the bank. Returns True on install.

        Keyframe: installs when (epoch, term, version) >= the slot's tuple
        (equal tuple + different checksum = owner repair); lower = stale,
        dropped. Patch: applies only when it chains from the slot's exact
        (version, checksum); a superseded patch (new_version <= slot
        version) is dropped; anything else parks behind a gap.
        """
        if (os.environ.get('MESH_DYN_ENABLE') == '1' or getattr(self, '_dyn_publication_enabled', False)) and not getattr(self, '_legacy_expert_lane_authorized', False):
            return False
        torch, decode, _encode = _codec()
        key = entry.wire_key
        if frame is None:
            frame = self._read_blob_with_transient_retry(entry)
            if frame is None:
                return False
        try:
            artifact = ExpertStateArtifact.from_bytes(frame)
        except Exception as exc:  # noqa: BLE001 - corrupt/foreign frame
            self._bump("evl_apply_failures")
            logger.error(
                "EVL row %s/%s lsn %s unparseable: %s",
                self.run_id, key, entry.lsn, exc,
            )
            self._drop_rows([entry.lsn])
            return False
        manifest = artifact.manifest
        if str(manifest.codec) != _CODEC:
            # Live codec fence (federated_relora_async.py ~2671): a frame
            # in another codec can never install on a consumer.
            self._bump("evl_refused_codec")
            self._drop_rows([entry.lsn])
            return False
        with self._lock:
            slot = self._slots.get(key)
        expected_alpha = slot.alpha_numel if slot is not None else None
        expected_carry = slot.carry_numel if slot is not None else None
        if manifest.kind == "keyframe":
            authority = self._frame_authority(manifest, slot)
            higher_authority = (
                self._allow_epoch_reroot
                and slot is not None
                and authority > slot.authority()
            )
            if self._allow_epoch_reroot:
                offered_order = (
                    int(manifest.membership_epoch),
                    int(manifest.writer_term),
                    int(manifest.new_version),
                )
                is_stale = slot is not None and (
                    authority < slot.authority()
                    or (not higher_authority and offered_order < slot.order_key())
                )
            else:
                is_stale = slot is not None and (
                    authority < slot.authority()
                    or int(manifest.new_version) < slot.version
                )
            if is_stale:
                self._bump("evl_stale_skipped")
                if not self._row_applied(entry.lsn):
                    self._drop_rows([entry.lsn])
                return False
            same_version = slot is not None and int(manifest.new_version) == slot.version
            if self._allow_epoch_reroot:
                same_version_reroot = (
                    higher_authority
                    and (
                        int(manifest.new_version) < slot.version
                        or (same_version and str(manifest.new_checksum) != slot.checksum)
                    )
                )
            else:
                same_version_reroot = (
                    same_version
                    and str(manifest.new_checksum) != slot.checksum
                    and authority > slot.authority()
                )
            if same_version_reroot:
                # Strictly higher (epoch, term) at the held version: a
                # promotion/handoff re-root (terms only advance through
                # assignment CAS). Replace the slot below; counted.
                self._bump("evl_term_reroots")
            if (
                same_version
                and str(manifest.new_checksum) != slot.checksum
                and not same_version_reroot
            ):
                # Same version, different content, same authority: the
                # consumer REFUSES this class at prepare/commit (the 51f2
                # fork spread exactly this way). The bank keeps what it
                # verified first; the row is dropped and counted.
                self._bump("evl_equivocations")
                logger.error(
                    "EVL same-version keyframe conflict %s/%s v%s lsn %s: "
                    "held %s, offered %s (refused)",
                    self.run_id, key, manifest.new_version, entry.lsn,
                    slot.checksum[:12], str(manifest.new_checksum)[:12],
                )
                if not self._row_applied(entry.lsn):
                    self._drop_rows([entry.lsn])
                return False
            try:
                decoded = decode(
                    artifact.payload, torch.empty(0, dtype=torch.int8),
                    expected_kind="keyframe", expected_base_version=-1,
                    expected_new_version=int(manifest.new_version),
                    expected_state_checksum=str(manifest.new_checksum),
                    expected_alpha_count=expected_alpha,
                    expected_carry_count=expected_carry,
                    expected_contributor_count=self._contributor_count,
                    device="cpu",
                )
                if slot is not None and decoded.codes.numel() != slot.code_numel:
                    raise ValueError(
                        f"code geometry {decoded.codes.numel()} != slot "
                        f"{slot.code_numel}"
                    )
                if (
                    self._code_numel is not None
                    and decoded.codes.numel() != self._code_numel
                ):
                    raise ValueError(
                        f"code geometry {decoded.codes.numel()} != run "
                        f"geometry {self._code_numel}"
                    )
                if slot is not None and not higher_authority and int(decoded.scale_version) < slot.scale_version:
                    # Within the same authority, keyframe scale never regresses.
                    raise ValueError(
                        f"scale regression {slot.scale_version} -> "
                        f"{decoded.scale_version}"
                    )
            except Exception as exc:  # noqa: BLE001 - codec refusal
                self._bump("evl_apply_failures")
                self._quarantine_row(entry, "keyframe_decode_failed", exc)
                return False
            if same_version and not same_version_reroot:
                # Identical content re-published (different bytes/update
                # id): DECODED and verified above, so the owner's own
                # absolute at the tail becomes the served snapshot.
                self._bump("evl_duplicates")
                if authority > slot.authority():
                    # Review round-12 P1: a content-identical absolute under a
                    # HIGHER authority (a lineage reset that changed no
                    # bytes) must advance the live slot's authority, or a
                    # delayed conflicting frame at an in-between authority
                    # still replaces the bank's bytes.
                    import dataclasses as _dc
                    advanced = _dc.replace(
                        slot,
                        membership_epoch=int(manifest.membership_epoch),
                        writer_term=int(manifest.writer_term),
                        lineage_epoch=int(authority[2]),
                        latest_update_id=str(manifest.update_id),
                        lsn=int(entry.lsn),
                    )
                    with self._lock:
                        self._slots[key] = advanced
                        self._root_cache = None
                        self._admit[key] = max(
                            self._admit.get(key, (-1, -1)),
                            (advanced.membership_epoch, advanced.writer_term),
                        )
                    slot = advanced
                    self._bump("evl_authority_advanced_in_place")
                self._book((
                    "snapshot", key, slot.version, slot.checksum,
                    entry.cid, entry.nbytes, time.time(), frame,
                ))
                self._bump("evl_snapshots")
                # Serve the new snapshot with no SQL (R5b).
                self._absolute_memo[key] = (
                    (int(slot.lsn), int(slot.version), str(slot.checksum)),
                    str(entry.cid),
                )
                # No watermark move here: the worker's cursor passes this
                # row with its page. Jumping the watermark to this lsn
                # passed other workers' unapplied rows.
                return False
        else:
            if slot is not None and int(manifest.new_version) <= slot.version:
                self._bump("evl_stale_skipped")
                if not self._row_applied(entry.lsn):
                    self._drop_rows([entry.lsn])
                return False
            consolidated = str(manifest.update_id).startswith("evl-cons-")
            if (
                not consolidated
                and int(manifest.new_version) != int(manifest.base_version) + 1
            ):
                # The consumer's patch law: prepare_code_install expects
                # base+1 exactly for an OWNER patch (a jump is keyframe-only
                # unless the consumer opted into consolidations, which a
                # relay bank always does: it chains from any exact base).
                self._bump("evl_refused_patch_span")
                self._drop_rows([entry.lsn])
                return False
            authority = self._frame_authority(manifest, slot)
            if slot is not None and authority < slot.authority():
                # B5: a patch below the slot's authority (a fenced old
                # holder's late publication) must never re-root a promoted
                # slot, whatever its version (Review EVL r1 P0).
                self._bump("evl_stale_term_skipped")
                if not self._row_applied(entry.lsn):
                    self._drop_rows([entry.lsn])
                return False
            if (
                slot is None
                or slot.version != int(manifest.base_version)
                or slot.checksum != str(manifest.base_checksum)
            ):
                self._park(entry)
                return False
            with self._pin_slot(key):
                with self._lock:
                    cur_slot = self._slots.get(key)
                    base_codes = (
                        cur_slot.codes
                        if (
                            cur_slot is not None
                            and cur_slot.version == int(manifest.base_version)
                            and cur_slot.checksum == str(manifest.base_checksum)
                            and cur_slot.tensors_loaded()
                        )
                        else None
                    )
                    base_scale_version = cur_slot.scale_version if cur_slot is not None else 0
                if base_codes is None:
                    for attempt in range(3):
                        if attempt > 0:
                            self._bump("evl_hydration_retries")
                            time.sleep(0.01 * attempt)
                        hydrated = self._hydrate_slot(key, clone=False)
                        with self._lock:
                            cur_slot = self._slots.get(key)
                            if (
                                cur_slot is not None
                                and cur_slot.version == int(manifest.base_version)
                                and cur_slot.checksum == str(manifest.base_checksum)
                                and cur_slot.tensors_loaded()
                            ):
                                base_codes = cur_slot.codes
                                base_scale_version = cur_slot.scale_version
                            elif hydrated is not None and hydrated.tensors_loaded():
                                base_codes = hydrated.codes
                                base_scale_version = hydrated.scale_version
                        if base_codes is not None:
                            break
                    if base_codes is None:
                        self._park(entry)
                        return False
                try:
                    decoded = decode(
                        artifact.payload, base_codes,
                        expected_kind="patch",
                        expected_base_version=int(manifest.base_version),
                        expected_new_version=int(manifest.new_version),
                        expected_state_checksum=str(manifest.new_checksum),
                        expected_alpha_count=expected_alpha,
                        expected_carry_count=expected_carry,
                        expected_contributor_count=self._contributor_count,
                        device="cpu",
                    )
                    scale_ceiling = (
                        None if consolidated else base_scale_version + 1
                    )
                    if int(decoded.scale_version) < base_scale_version or (
                        scale_ceiling is not None
                        and int(decoded.scale_version) > scale_ceiling
                    ):
                        # The consumer's patch law: scale advances by at most
                        # one per owner patch and never rewinds (a consolidation
                        # installs under the jump law: scale >= current).
                        raise ValueError(
                            f"scale progression {base_scale_version} -> "
                            f"{decoded.scale_version} is not a patch step"
                        )
                except Exception as exc:  # noqa: BLE001 - codec refusal
                    self._bump("evl_apply_failures")
                    self._quarantine_row(entry, "patch_decode_failed", exc)
                    return False
        if self._contributor_count is None:
            self._contributor_count = int(decoded.contribution_sequences.numel())
        if self._code_numel is None:
            self._code_numel = int(decoded.codes.numel())
        new_slot = _Slot(
            key=manifest.key,
            codes=decoded.codes.contiguous(),
            alphas=decoded.alphas.contiguous(),
            scale_rows=decoded.scale_rows,
            carry=decoded.carry.contiguous(),
            scale_version=int(decoded.scale_version),
            version=int(manifest.new_version),
            checksum=str(decoded.state_checksum),
            contribution_sequences=decoded.contribution_sequences.contiguous(),
            membership_epoch=int(manifest.membership_epoch),
            writer_term=int(manifest.writer_term),
            assignment_revision=int(manifest.assignment_revision),
            source_step=int(manifest.source_step),
            activation_step=int(manifest.activation_step),
            last_restart_version=int(manifest.last_restart_version),
            fold_cadence=manifest.fold_cadence,
            fleet_fold_clock=_durable_fleet_clock(manifest.fleet_fold_clock),
            restart_rewarm_steps=manifest.restart_rewarm_steps,
            latest_update_id=str(manifest.update_id),
            lsn=int(entry.lsn),
            lineage_epoch=int(authority[2]),
            updated_at=float(entry.stored_at) if float(entry.stored_at or 0.0) > 0.0 else time.time(),
        )
        now = time.time()
        # Bank publish under the log lock ONLY. Everything after it (mark
        # applied, snapshot encode + blob put, retention + blob collection)
        # used to run inside this lock too; retention takes the store's
        # INDEX lock, which the evidence mailbox writes hold for seconds
        # at a time, so one applier holding the log lock parked the other
        # appliers AND every plan() call -- relay_d applied ~34 rows/min
        # with an idle CPU while ~200/min arrived, and its consumers
        # starved (51f5 2026-09-04 02:40Z). The slot is published first,
        # so a plan() that races the snapshot/retention simply serves the
        # new tail via the logged row until the snapshot lands.
        batch_active = getattr(self._bookkeeping, "ops", None) is not None
        with self._lock:
            self._slots[key] = new_slot
            vts = self._version_timestamps.setdefault(key, collections.OrderedDict())
            if int(new_slot.version) not in vts:
                vts[int(new_slot.version)] = float(new_slot.updated_at)
                while len(vts) > 16:
                    vts.popitem(last=False)
            self._track_slot_resident_locked(key, new_slot)
            if batch_active:
                self._unflushed_slot_keys[key] = self._unflushed_slot_keys.get(key, 0) + 1
                bkeys = getattr(self._bookkeeping, "keys", None)
                if bkeys is None:
                    bkeys = self._bookkeeping.keys = {}
                bkeys[key] = bkeys.get(key, 0) + 1
            self._root_cache = None
            self._admit[key] = max(
                self._admit.get(key, (-1, -1)),
                (new_slot.membership_epoch, new_slot.writer_term),
            )
        self._book(("applied", int(entry.lsn)))
        self._clear_quarantined_for_key(key, int(new_slot.version))
        self._bump("evl_applied")
        if manifest.kind == "keyframe":
            # The owner's own absolute IS the snapshot: register its cid,
            # no re-encode.
            self._book((
                "snapshot", key, new_slot.version, new_slot.checksum,
                entry.cid, entry.nbytes, now, None,
            ))
            self._bump("evl_snapshots")
            # A no-base request serves the owner's own absolute straight
            # from the memo: no snapshot SQL, no encode (R5b).
            self._absolute_memo[key] = (
                (int(new_slot.lsn), int(new_slot.version), str(new_slot.checksum)),
                str(entry.cid),
            )
        elif new_slot.version % self.snapshot_every == 0:
            try:
                snap = self._encode_absolute(new_slot)
            except Exception as exc:  # noqa: BLE001 - encode refusal
                self._bump("evl_apply_failures")
                logger.error(
                    "EVL snapshot encode failed for %s/%s v%s: %s",
                    self.run_id, key, new_slot.version, exc,
                )
            else:
                cid = self.store.blobs.put(snap)
                self._book((
                    "snapshot", key, new_slot.version, new_slot.checksum,
                    cid, len(snap), now, snap,
                ))
                self._bump("evl_snapshots")
                self._absolute_memo[key] = (
                    (int(new_slot.lsn), int(new_slot.version), str(new_slot.checksum)),
                    str(cid),
                )
        self._book(("retain", key, self.retain_snapshots, int(new_slot.version)))
        if retry_parked:
            self._retry_parked(key)
        if not batch_active:
            with self._lock:
                self._evict_slot_tensors_locked()
        return True

    def _park(self, entry: LogEntry) -> None:
        with self._lock:
            parked = self._parked.setdefault(entry.wire_key, [])
            if not parked:
                self._bump("evl_gaps")
            if all(e.lsn != entry.lsn for e in parked):
                parked.append(entry)
                parked.sort(key=lambda e: (e.new_version, e.lsn))
                self._bump("evl_parked")
            slot = self._slots.get(entry.wire_key)
            bank_version = slot.version if slot is not None else "none"
        logger.warning(
            "EVL gap: %s/%s patch v%s->v%s lsn %s parked (bank at v%s)",
            self.run_id, entry.wire_key, entry.base_version,
            entry.new_version, entry.lsn, bank_version,
        )
        if self._on_gap is not None:
            try:
                self._on_gap(self.run_id, entry.wire_key)
            except Exception:  # noqa: BLE001 - a hook must never stop the applier
                logger.exception("EVL gap hook failed for %s", entry.wire_key)

    def _retry_parked(self, key: str) -> None:
        """Drain a key's parked rows in version order after an install:
        superseded rows drop, chaining patches apply, the rest wait."""
        with self._lock:
            if key not in self._parked:
                return
            while True:
                parked = self._parked.get(key)
                if not parked:
                    break
                slot = self._slots.get(key)
                progressed = False
                for entry in list(parked):
                    if slot is not None and entry.new_version <= slot.version:
                        parked.remove(entry)
                        self._bump("evl_stale_skipped")
                        if not self._row_applied(entry.lsn):
                            self._drop_rows([entry.lsn])
                        continue
                    if (
                        slot is not None
                        and entry.kind == "patch"
                        and entry.base_version == slot.version
                        and entry.base_checksum == slot.checksum
                    ):
                        parked.remove(entry)
                        if self._install_entry(entry, retry_parked=False):
                            progressed = True
                            break
                        # A refused candidate (dropped by the install law)
                        # must not stop the scan: a later candidate may
                        # chain (Review EVL r2 P1).
                        continue
                if not progressed:
                    break
            if not self._parked.get(key):
                self._parked.pop(key, None)
                self._bump("evl_gap_healed")
                logger.info("EVL gap healed: %s/%s", self.run_id, key)

    def _encode_absolute(self, slot: _Slot) -> bytes:
        torch, _decode, encode = _codec()
        encoded = encode(
            slot.codes, slot.codes, slot.alphas, slot.carry, kind="keyframe",
            base_version=-1, new_version=int(slot.version),
            scale_version=int(slot.scale_version),
            scale_rows=slot.scale_rows,
            contribution_sequences=slot.contribution_sequences,
            restart_after_apply=False,
        )
        if encoded.state_checksum != slot.checksum:
            raise RuntimeError(
                f"relay absolute checksum {encoded.state_checksum[:12]} != "
                f"bank {slot.checksum[:12]} for {slot.key.wire_key}"
            )
        artifact = ExpertStateArtifact.create(
            run_id=self.run_id, membership_epoch=int(slot.membership_epoch),
            key=slot.key, kind="keyframe", codec=_CODEC, base_version=-1,
            new_version=int(slot.version), update_id=f"evl-snap-{slot.lsn}",
            source_step=int(slot.source_step),
            activation_step=int(slot.activation_step), base_checksum="",
            new_checksum=slot.checksum, payload=encoded.payload,
            last_restart_version=int(slot.last_restart_version),
            fold_cadence=slot.fold_cadence,
            fleet_fold_clock=slot.fleet_fold_clock,
            restart_rewarm_steps=slot.restart_rewarm_steps,
            writer_term=int(slot.writer_term),
            assignment_revision=int(slot.assignment_revision),
            lineage_epoch=int(getattr(slot, "lineage_epoch", 0)),  # Review round-11: relay heads carry the owner's lineage
        )
        return artifact.to_bytes()

    # ----------------------------------------------------------- recovery --
    def _slot_from_artifact(
        self, artifact: ExpertStateArtifact, decoded, lsn: int
    ) -> _Slot:
        manifest = artifact.manifest
        return _Slot(
            key=manifest.key, codes=decoded.codes.contiguous(),
            alphas=decoded.alphas.contiguous(),
            scale_rows=decoded.scale_rows,
            carry=decoded.carry.contiguous(),
            scale_version=int(decoded.scale_version),
            version=int(manifest.new_version),
            checksum=str(decoded.state_checksum),
            contribution_sequences=decoded.contribution_sequences.contiguous(),
            membership_epoch=int(manifest.membership_epoch),
            writer_term=int(manifest.writer_term),
            assignment_revision=int(manifest.assignment_revision),
            source_step=int(manifest.source_step),
            activation_step=int(manifest.activation_step),
            last_restart_version=int(manifest.last_restart_version),
            fold_cadence=manifest.fold_cadence,
            fleet_fold_clock=_durable_fleet_clock(manifest.fleet_fold_clock),
            restart_rewarm_steps=manifest.restart_rewarm_steps,
            latest_update_id=str(manifest.update_id), lsn=int(lsn),
            lineage_epoch=int(getattr(manifest, "lineage_epoch", 0)),
            updated_at=time.time(),
        )

    def _decode_snapshot(self, snapshot: dict):
        """(artifact, decoded) for one snapshot row, or None on failure."""
        torch, decode, _encode = _codec()
        try:
            frame = self.store.blobs.get(snapshot["cid"])
            artifact = ExpertStateArtifact.from_bytes(frame)
            decoded = decode(
                artifact.payload, torch.empty(0, dtype=torch.int8),
                expected_kind="keyframe", expected_base_version=-1,
                expected_new_version=int(artifact.manifest.new_version),
                expected_state_checksum=str(artifact.manifest.new_checksum),
                device="cpu",
            )
        except Exception as exc:  # noqa: BLE001 - unusable snapshot
            self._bump("evl_apply_failures")
            logger.error(
                "EVL snapshot %s/%s v%s unusable: %s",
                self.run_id, snapshot.get("wire_key"), snapshot.get("version"),
                exc,
            )
            return None
        if int(artifact.manifest.new_version) != int(snapshot["version"]):
            self._bump("evl_apply_failures")
            return None
        return artifact, decoded

    def _recover(self) -> None:
        """Rebuild the bank: newest usable snapshot per key, then every row
        the snapshot does not cover, in version order (gaps re-park)."""
        _require_legacy_evl(authorized=getattr(self, '_legacy_expert_lane_authorized', False))
        load_q = getattr(self.store, "evl_quarantine_list", None)
        if callable(load_q):
            try:
                for qrec in load_q(self.run_id):
                    self._quarantined[int(qrec["lsn"])] = dict(qrec)
            except Exception:  # noqa: BLE001
                logger.exception("EVL failed to load persisted quarantine for %s", self.run_id)
        rows = self.store.evl_rows(self.run_id)
        by_key: dict[str, list[dict]] = {}
        for row in rows:
            by_key.setdefault(str(row["wire_key"]), []).append(row)
            self._admit[str(row["wire_key"])] = max(
                self._admit.get(str(row["wire_key"]), (-1, -1)),
                (int(row["membership_epoch"]), int(row["writer_term"])),
            )
        keys = set(by_key) | set(self.store.evl_keys(self.run_id))
        cid_to_lsn = {str(r["cid"]): int(r["lsn"]) for r in rows}
        for key in sorted(keys):
            slot = None
            for snapshot in self.store.evl_snapshots(self.run_id, key):
                loaded = self._decode_snapshot(snapshot)
                if loaded is None:
                    continue
                artifact, decoded = loaded
                lsn = cid_to_lsn.get(str(snapshot["cid"]))
                if lsn is None:
                    match = _SNAP_UPDATE_RE.match(artifact.manifest.update_id)
                    lsn = int(match.group(1)) if match else 0
                slot = self._slot_from_artifact(artifact, decoded, lsn)
                break
            if slot is not None:
                self._slots[key] = slot
                self._track_slot_resident_locked(key, slot)
                self._admit[key] = max(
                    self._admit.get(key, (-1, -1)),
                    (slot.membership_epoch, slot.writer_term),
                )
                if self._contributor_count is None:
                    self._contributor_count = int(slot.contributor_numel)
                if self._code_numel is None:
                    self._code_numel = int(slot.code_numel)
            for row in by_key.get(key, []):
                if (
                    slot is not None
                    and int(row["applied"])
                    and int(row["new_version"]) <= slot.version
                ):
                    continue
                self._install_entry(_entry_from_row(row), retry_parked=False)
                slot = self._slots.get(key)
            self._retry_parked(key)
            with self._lock:
                self._evict_slot_tensors_locked()
        self._root_cache = None
        self._last_lsn = max(self._last_lsn, self.store.evl_last_lsn(self.run_id))
        with self._done_cv:
            self._applied_watermark = max(self._applied_watermark, self._last_lsn)
        logger.info(
            "EVL %s recovered: %d keys, %d gapped, last lsn %d",
            self.run_id, len(self._slots), len(self._parked), self._last_lsn,
        )

    # -------------------------------------------------------------- serve --
    def plan(
        self, have, *, want_all: bool = False,
        max_bytes: int = 64 * 1024 * 1024, jump_patches: bool = False,
        priority_keys: Iterable[str] | None = None,
        max_staleness_versions: int = 0,
        max_staleness_seconds: float = 0.0,
        composer_id: int | None = None,
        sample_k: int | None = None,
        fleet_size: int | None = None,
        owner_of: Callable[[int, int], int] | None = None,
    ) -> tuple[list[ServeItem], bool]:
        """One item per key that needs serving (spec section 3.1 "Serve").

        ``have``: iterable of (wire_key, version, checksum). Keys equal to
        the bank are omitted; keys the bank does not hold are omitted;
        a consumer AHEAD of the bank is omitted (counted). ``want_all``
        serves every key the bank holds that ``have`` does not match.
        Returns (items, truncated): once the served bytes exceed
        ``max_bytes`` no further items are added and ``truncated`` is
        True when something was left unserved (the consumer re-syncs).
        Contract: ``truncated`` is False ONLY when every differing key up
        to the page frontier is on the page -- a key whose absolute could
        not be encoded also marks the page truncated. A consumer AHEAD of
        this replica on a key is missing nothing of it (not truncated).
        """
        _require_legacy_evl(authorized=getattr(self, '_legacy_expert_lane_authorized', False))
        have_map: dict[str, tuple[int, str]] = {}
        for wire_key, version, checksum in have:
            have_map[str(wire_key)] = (int(version), str(checksum))
        eff_max_stale_v = max(0, int(max_staleness_versions or 0))
        eff_max_stale_s = max(0.0, float(max_staleness_seconds or 0.0))
        if self._sealed_max_staleness_versions is not None:
            # Relay-side bound from the sealed RunObject: clients cannot exceed the sealed W.
            eff_max_stale_v = min(eff_max_stale_v, int(self._sealed_max_staleness_versions))
        if self._sealed_max_staleness_seconds is not None and self._sealed_max_staleness_seconds > 0.0:
            eff_max_stale_s = (
                min(eff_max_stale_s, float(self._sealed_max_staleness_seconds))
                if eff_max_stale_s > 0.0
                else float(self._sealed_max_staleness_seconds)
            )
        if eff_max_stale_v > 0 and bool(getattr(self._expert_policy, "census", False)):
            # a sealed learner census: a standing version is held back for one sealed wait at most
            from mesh.runtime.expert_census import staleness_bound_s as _census_staleness_bound_s

            eff_max_stale_s = _census_staleness_bound_s(self._expert_policy, eff_max_stale_s)
        # A lagging consumer must catch up faster than publications arrive.
        # Reconstructing each old base can spend the whole page CPU budget on
        # a few keys. Absolutes are shared across consumers and hole-tolerant.
        absolute_lag = max(1, int(os.environ.get("MESH_EVL_ABSOLUTE_LAG", "4")))
        if jump_patches and eff_max_stale_v > 0:
            # Keep deferred non-routed experts on the consolidated-delta path instead of
            # falling off into a 5.87 MB keyframe right at the staleness boundary W.
            absolute_lag = max(absolute_lag, eff_max_stale_v + 2)
        with self._lock:
            if (
                priority_keys is not None
                or eff_max_stale_v > 0
                or eff_max_stale_s > 0.0
            ):
                from mesh.runtime.expert_sync_scale import (
                    resolve_sampling_fleet_size,
                    select_sync_plan_keys,
                )

                if sample_k is not None:
                    eff_sample_k = max(0, int(sample_k))
                elif self._sealed_sample_k is not None:
                    eff_sample_k = int(self._sealed_sample_k)
                else:
                    eff_sample_k = int(self._expert_policy.sample_k)
                if fleet_size is not None:
                    eff_fleet_size = max(0, int(fleet_size))
                else:
                    eff_fleet_size = resolve_sampling_fleet_size(
                        self._expert_policy, fallback_world_size=1
                    )
                slot_vers = {k: int(s.version) for k, s in self._slots.items()}
                slot_upd = {k: float(s.updated_at) for k, s in self._slots.items()}
                slot_vts = {
                    k: dict(vmap) for k, vmap in self._version_timestamps.items()
                }
                keys, deferred_stale = select_sync_plan_keys(
                    slot_vers,
                    have_map,
                    want_all=want_all,
                    priority_keys=priority_keys,
                    max_staleness_versions=eff_max_stale_v,
                    slot_updated_at=slot_upd,
                    version_timestamps=slot_vts,
                    max_staleness_seconds=eff_max_stale_s,
                    composer_id=composer_id,
                    sample_k=eff_sample_k,
                    fleet_size=eff_fleet_size,
                    owner_of=owner_of,
                )
                if deferred_stale:
                    self._bump("evl_staleness_deferred", float(deferred_stale))
            else:
                if want_all:
                    keys = sorted(self._slots)
                else:
                    keys = sorted(k for k in have_map if k in self._slots)
                # Give stale keys first service; lexicographic pages otherwise
                # revisit rapidly advancing early keys while later keys starve.
                keys.sort(key=lambda k: (
                    -max(0, self._slots[k].version - have_map.get(k, (-1, ""))[0]),
                    k,
                ))
            # FAIR PAGES (b134 relay_d): that order puts every no-base /
            # far-behind key (an absolute, the expensive class) ahead of
            # every key 1..absolute_lag behind a valid base (a logged patch
            # or chain, ~25 KB at cache cost), so budget-cut pages were all
            # absolutes and the cheap keys starved. Absolutes keep the
            # front of the page but only a bounded share of it while cheap
            # keys wait; the rest are deferred behind the cheap keys.
            chain_ok = _serve_chain_enabled()
            cheap_keys = set()
            for k in keys:
                held = have_map.get(k)
                if held is None or held[0] < 0:
                    continue
                gap = self._slots[k].version - held[0]
                if gap == 1 or (chain_ok and 1 < gap <= absolute_lag):
                    cheap_keys.add(k)
        items: list[ServeItem] = []
        total = 0
        truncated = False
        omitted_keys: list[str] = []
        encode_busy = 0
        # PAGE BUDGET (51f5 box-n stall, 2026-09-03): a consumer far behind
        # asked for one 192 MiB page; planning it means reconstructing a
        # consolidated patch per key (CPU-bound, ~0.1 s each on the python
        # relay) for thousands of keys, so the page took longer than the
        # consumer's 120 s stream deadline. The client reads a whole page
        # before installing anything, so it installed NOTHING, forever
        # (relay_d: 1,300 items planned, 4 streamed; box-n: items flat for an
        # hour). Bound every page by item count AND planning wall time in
        # addition to bytes; ``truncated`` makes the consumer re-sync at
        # once, so a small page every few seconds is steady progress.
        page_max_items, page_budget_s = _plan_budget()
        share = _absolute_share()
        absolute_item_cap = max(1, int(page_max_items * share))
        absolute_byte_cap = int(max_bytes) * share
        absolute_budget_s = page_budget_s * share
        cheap_left = len(cheap_keys)
        deferred: list[str] = []
        absolute_items = 0
        absolute_bytes = 0
        # Where the page's time went: in _absolute (lookup = SQL rows + blob
        # read/verify, build = encode), the slot clone under the bank lock
        # (slot), and logged step / chain / consolidation serving (patch),
        # for the budget-cut reason counter.
        absolute_timing = {"lookup_s": 0.0, "build_s": 0.0, "slot_s": 0.0, "patch_s": 0.0}
        started = time.monotonic()
        # ``deferred`` fills only while ``keys`` is iterated (cheap_left
        # reaches 0 with the last cheap key), so chain() sees it complete.
        for key in itertools.chain(keys, deferred):
            if items and (
                len(items) >= page_max_items
                or (time.monotonic() - started) > page_budget_s
            ):
                truncated = True
                if len(items) >= page_max_items:
                    self._bump("evl_plan_truncated_items")
                else:
                    self._bump("evl_plan_truncated_budget")
                    elapsed = time.monotonic() - started
                    spent = {
                        "absolute_lookup": absolute_timing["lookup_s"],
                        "absolute_build": absolute_timing["build_s"],
                        "slot": absolute_timing["slot_s"],
                        "patch": absolute_timing["patch_s"],
                    }
                    spent["other"] = max(0.0, elapsed - sum(spent.values()))
                    self._bump(
                        "evl_plan_truncated_budget_"
                        + max(sorted(spent), key=spent.get)
                    )
                break
            if key in cheap_keys:
                cheap_left -= 1
            elif cheap_left > 0 and (
                absolute_items >= absolute_item_cap
                or absolute_bytes >= absolute_byte_cap
                or absolute_timing["lookup_s"] + absolute_timing["build_s"]
                >= absolute_budget_s
            ):
                deferred.append(key)
                self._bump("evl_plan_absolutes_deferred")
                continue
            slot_started = time.monotonic()
            with self._lock:
                slot = self._slots.get(key)
                if slot is None:
                    absolute_timing["slot_s"] += time.monotonic() - slot_started
                    continue
                held = have_map.get(key)
                if held is not None:
                    held_version, held_checksum = held
                    # Compare scalar identity before copying codes/carry. Most
                    # keys match on a steady consumer; cloning every matching
                    # full expert under this shared lock burns the page budget
                    # and blocks other consumers and the bank appliers.
                    if held_version == slot.version and held_checksum == slot.checksum:
                        absolute_timing["slot_s"] += time.monotonic() - slot_started
                        continue
                    if held_version > slot.version:
                        # The consumer already holds a NEWER version than
                        # this replica: nothing of the relay's is missing,
                        # so the page stays complete for it (evl_lag_s means
                        # "holds everything the relay had"). Deliberately NOT
                        # truncated: replicas are routinely ahead of each
                        # other and the relay->relay anti-entropy pull uses
                        # this planner -- truncating would hot-loop it.
                        self._bump("evl_consumer_ahead")
                        absolute_timing["slot_s"] += time.monotonic() - slot_started
                        continue
                meta = slot.meta()
            view = None
            patch_started = time.monotonic()
            absolute_timing["slot_s"] += patch_started - slot_started

            def _ensure_view():
                nonlocal view
                if view is not None:
                    return view
                view = self._hydrate_slot(key, clone=True)
                return view

            item = None
            no_base = held is not None and held[0] < 0
            if no_base:
                # r38 Review #1: the consumer holds NOTHING usable for this key
                # (repair debt / an armed operator resync report version -1):
                # only an absolute re-roots it; owner patches are refused
                # under debt and a chain would install nothing.
                self._bump("evl_no_base_absolute_requests")
            far_behind = (
                held is not None and not no_base
                and meta.version - held[0] > absolute_lag
            )
            if far_behind:
                self._bump("evl_far_behind_absolute_requests")
            if held is not None and not no_base and held[0] < meta.version and not far_behind:
                if meta.version == held[0] + 1:
                    # One step behind: the owner's OWN logged patch is a
                    # NORMAL patch every consumer installs (base+1, scale
                    # within +1). Nothing synthetic is served on the
                    # default path (Review EVL r2 P0): no owner row -> the
                    # absolute.
                    item = self._logged_step(key, meta, held[0], held[1])
                    if item is not None:
                        self._bump("evl_slot_clones_avoided")
                    if item is None and jump_patches:
                        item = self._consolidated(
                            key, meta, held[0], held[1], bounded=True, clone_view=_ensure_view,
                        )
                else:
                    # 2..absolute_lag behind.
                    prefer_cons = jump_patches and bool(self._prefer_consolidated_delta)
                    chain = (
                        self._logged_chain(key, meta, held[0], held[1])
                        if _serve_chain_enabled() else None
                    )
                    if prefer_cons:
                        cons = self._consolidated(
                            key, meta, held[0], held[1], bounded=True, clone_view=_ensure_view,
                        )
                        if cons is _ENCODE_BUSY:
                            item = _ENCODE_BUSY
                            chain = None
                        elif cons is not None and (
                            chain is None or int(cons.nbytes) <= sum(int(c.nbytes) for c in chain)
                        ):
                            item = cons
                            chain = None
                    if chain:
                        chain_bytes = sum(int(c.nbytes) for c in chain)
                        fits = (
                            total + chain_bytes <= int(max_bytes)
                            and len(items) + len(chain) <= page_max_items
                        )
                        if not fits and items:
                            truncated = True
                            break
                        if not fits:
                            # r38 Review #7: a chain that cannot fit even an
                            # EMPTY page is never served partially (the
                            # consumer would drop the suffix); serve the
                            # single-item fallback for this key instead.
                            self._bump("evl_logged_chain_unfit")
                            chain = None
                    if chain:
                        items.extend(chain)
                        total += chain_bytes
                        self._bump("evl_slot_clones_avoided")
                        self._bump("evl_bytes_served", float(chain_bytes))
                        self._bump("evl_logged_chain_served", float(len(chain)))
                        self._bump("evl_logged_chain_keys")
                        absolute_timing["patch_s"] += time.monotonic() - patch_started
                        continue
                    if item is None and jump_patches:
                        # A multi-version patch installs ONLY on a consumer
                        # that asked for it: prepare_code_install permits a
                        # version jump for keyframes alone unless the client
                        # opted in (Review EVL r1 P0). Default: the absolute.
                        item = self._consolidated(
                            key, meta, held[0], held[1], bounded=True, clone_view=_ensure_view,
                        )
            absolute_timing["patch_s"] += time.monotonic() - patch_started
            served_absolute = item is None
            if item is None:
                absolute_started = time.monotonic()
                build_before = getattr(self._absolute_build, "s", 0.0)
                item = self._absolute(key, meta, bounded=True, clone_view=_ensure_view)
                build_s = getattr(self._absolute_build, "s", 0.0) - build_before
                absolute_timing["build_s"] += build_s
                absolute_timing["lookup_s"] += max(
                    0.0, time.monotonic() - absolute_started - build_s
                )
            if item is _ENCODE_BUSY:
                # Every encode slot is taken: never queue a handler behind
                # another planner's encode. The key stays unserved (the page
                # is truncated, the consumer re-syncs); keys with a stored
                # absolute or a cheap patch are still served below.
                encode_busy += 1
                continue
            if item is None:
                # Page contract (b129 RCA / evl_lag_s): a key that differs
                # from the consumer but could not be encoded is NOT served,
                # so the page is incomplete -- report it truncated. A
                # consumer only treats an untruncated page as proof that it
                # holds everything the relay had.
                omitted_keys.append(key)
                self._bump("evl_plan_omitted_unencodable")
                continue
            if items and total + int(item.nbytes) > int(max_bytes):
                # Prospective page bound (Review EVL r2 P1): never exceed
                # max_bytes once one item is on the page.
                truncated = True
                break
            items.append(item)
            total += item.nbytes
            if served_absolute:
                absolute_items += 1
                absolute_bytes += int(item.nbytes)
            self._bump("evl_bytes_served", float(item.nbytes))
        if omitted_keys:
            logger.debug(
                "EVL plan: %d differing key(s) could not be encoded; page "
                "marked truncated: %s",
                len(omitted_keys), ",".join(omitted_keys[:8]),
            )
            truncated = True
        if encode_busy:
            self._bump("evl_plan_encode_busy", float(encode_busy))
            truncated = True
        return items, truncated

    def _logged_chain(
        self, key: str, view: _Slot, held_version: int, held_checksum: str,
    ) -> list[ServeItem] | None:
        """The owner's logged patches ``held -> held+1 -> ... -> tail`` as
        one item per step, in install order, when every step is a stored,
        applied, non-relay patch that chains by checksum and carries the
        view's authority; None when any link is missing (the caller falls
        back to a consolidation / absolute). Each link is a NORMAL base+1
        patch, so a consumer that never opted into jump patches installs
        the chain exactly as it installs the live stream."""
        want = int(view.version) - int(held_version)
        if want < 2:
            return None
        rows = self.store.evl_rows(
            self.run_id, key, min_version=int(held_version) + 1,
        )
        by_version: dict[int, list] = {}
        for row in rows:
            by_version.setdefault(int(row["new_version"]), []).append(row)
        chain: list[ServeItem] = []
        cur_version, cur_checksum = int(held_version), str(held_checksum)
        for _ in range(want):
            next_version = cur_version + 1
            link = None
            for row in by_version.get(next_version, ()):
                if (
                    str(row.get("kind")) != "patch"
                    or str(row.get("update_id", "")).startswith("evl-")
                    or int(row["base_version"]) != cur_version
                    or str(row["base_checksum"]) != cur_checksum
                    or not _applied_for(row, view)
                ):
                    continue
                frame = self._serve_cached(str(row["cid"]))
                if frame is None:
                    continue
                _m = _parse_manifest(frame)
                if (
                    _m is None
                    or int(getattr(_m, "writer_term", 0)) != int(view.writer_term)
                    or int(getattr(_m, "lineage_epoch", 0)) != int(view.lineage_epoch)
                    or int(getattr(_m, "membership_epoch", -1)) != int(view.membership_epoch)
                ):
                    # Same rule as _logged_step (Review round-14 P1), with the
                    # complete authority tuple (r38 Review #4): a link
                    # stamped under an authority the view no longer holds
                    # would be refused as superseded; a chain through it
                    # cannot install.
                    self._bump("evl_logged_chain_authority_skipped")
                    continue
                link = ServeItem(
                    wire_key=key, kind="patch", cid=str(row["cid"]),
                    base_version=cur_version, new_version=next_version,
                    new_checksum=str(row["new_checksum"]), nbytes=len(frame),
                    payload=frame,
                )
                break
            if link is None:
                self._bump("evl_logged_chain_broken")
                return None
            chain.append(link)
            cur_version, cur_checksum = next_version, str(link.new_checksum)
        if cur_checksum != str(view.checksum):
            # The stored chain ends somewhere else than the bank's tail (a
            # re-root replaced the tail bytes at the same version).
            self._bump("evl_logged_chain_broken")
            return None
        return chain

    def _logged_step(
        self, key: str, view: _Slot | _SlotMeta, held_version: int, held_checksum: str,
    ) -> ServeItem | None:
        """The owner's own logged patch ``held -> tail`` when it chains
        from exactly what the consumer holds; None otherwise."""
        memo_key = (
            key, int(held_version), str(held_checksum),
            int(view.version), str(view.checksum), view.authority(),
        )
        if self._frame_cache.max_bytes > 0:
            with self._step_memo_lock:
                memo_cid = self._step_memo.get(memo_key)
                if memo_cid is not None:
                    self._step_memo.move_to_end(memo_key)
            if memo_cid is not None:
                frame = self._serve_cached(memo_cid)
                if frame is not None:
                    self._bump("evl_step_memo_hits")
                    self._bump("evl_logged_step_served")
                    return ServeItem(
                        wire_key=key, kind="patch", cid=str(memo_cid),
                        base_version=int(held_version), new_version=int(view.version),
                        new_checksum=str(view.checksum), nbytes=len(frame),
                        payload=frame,
                    )
        for row in self.store.evl_rows(self.run_id, key, min_version=view.version):
            if (
                str(row.get("kind")) != "patch"
                or str(row.get("update_id", "")).startswith("evl-")
                or int(row["new_version"]) != int(view.version)
                or int(row["base_version"]) != int(held_version)
                or str(row["base_checksum"]) != str(held_checksum)
                or str(row["new_checksum"]) != str(view.checksum)
                or not _applied_for(row, view)
            ):
                continue
            frame = self._serve_cached(str(row["cid"]))
            if frame is None:
                continue
            _m = _parse_manifest(frame)
            if (
                _m is None
                or int(getattr(_m, "writer_term", 0)) != int(view.writer_term)
                or int(getattr(_m, "lineage_epoch", 0)) != int(view.lineage_epoch)
                or int(getattr(_m, "membership_epoch", -1)) != int(view.membership_epoch)
            ):
                # Review round-14 P1: the logged patch was stamped under an
                # authority the view no longer holds (a same-content
                # lineage advance at its tail); consumers at the view's
                # authority refuse it as superseded, so serve a current
                # consolidation/absolute instead of retrying this row.
                self._bump("evl_logged_step_authority_skipped")
                continue
            if self._frame_cache.max_bytes > 0:
                with self._step_memo_lock:
                    self._step_memo[memo_key] = str(row["cid"])
                    self._step_memo.move_to_end(memo_key)
                    while len(self._step_memo) > 4096:
                        self._step_memo.popitem(last=False)
            self._bump("evl_logged_step_served")
            return ServeItem(
                wire_key=key, kind="patch", cid=str(row["cid"]),
                base_version=int(held_version), new_version=int(view.version),
                new_checksum=str(view.checksum), nbytes=len(frame),
                payload=frame,
            )
        return None

    @staticmethod
    def _frame_authority(manifest, slot) -> tuple[int, int, int]:
        """(membership_epoch, writer_term, lineage_epoch) of a frame for the
        authority comparison. A RELAY-generated frame (``evl-snap-*`` /
        ``evl-cons-*``) carrying lineage 0 comes from a peer that predates
        the lineage stamp: its lineage is UNKNOWN, not inferior (Review
        round-15 P1, the consumer's rule) -- under the slot's epoch+term it
        keeps the slot's learned lineage, and installs with it."""
        epoch = int(manifest.membership_epoch)
        term = int(manifest.writer_term)
        lineage = int(getattr(manifest, "lineage_epoch", 0))
        if (
            lineage == 0
            and str(manifest.update_id).startswith("evl-")
            and slot is not None
            and int(slot.membership_epoch) == epoch
            and int(slot.writer_term) == term
        ):
            lineage = int(slot.lineage_epoch)
        return (epoch, term, lineage)

    @staticmethod
    def _frame_matches(frame: bytes, view: _Slot) -> bool:
        """A cached frame is only servable when its manifest still names
        the bank's tail checksum (Review EVL r1 P1: caches keyed by version
        alone could hand out a stale absolute)."""
        manifest = _parse_manifest(frame)
        return (
            manifest is not None
            and int(manifest.new_version) == int(view.version)
            and str(manifest.new_checksum) == str(view.checksum)
            # A term/lineage re-root at the same version/checksum must not be
            # served from a cache stamped with the superseded authority.
            and int(getattr(manifest, "writer_term", 0)) == int(view.writer_term)
            and int(getattr(manifest, "lineage_epoch", 0)) == int(view.lineage_epoch)
            # r38 Review #4: the COMPLETE authority tuple. Consumers reject a
            # frame from another membership epoch outright.
            and int(getattr(manifest, "membership_epoch", -1)) == int(view.membership_epoch)
        )

    def get_cached_frame(self, cid: str) -> bytes | None:
        """Return verified frame bytes from RAM cache or blob store (used by FetchBlob)."""
        return self._serve_cached(cid)

    def _serve_cached(self, cid: str) -> bytes | None:
        if not self.store.blobs.has(cid):
            self._frame_cache.delete(cid)
            return None
        cached = self._frame_cache.get(cid)
        if cached is not None:
            self._bump("evl_frame_cache_hits")
            return cached
        try:
            frame = self.store.blobs.get(cid)
        except (OSError, CorruptBlob):
            self._frame_cache.delete(cid)
            return None
        self._bump("evl_frame_cache_misses")
        self._bump("evl_blob_disk_reads")
        if frame.startswith(_ARTIFACT_MAGIC):
            self._frame_cache.put(cid, frame)
        return frame

    def _consolidated(
        self, key: str, view: _Slot | _SlotMeta, held_version: int, held_checksum: str,
        *, bounded: bool = False, clone_view: Callable | None = None,
    ) -> ServeItem | None | object:
        def _lookup_cached() -> ServeItem | None:
            cached = self.store.evl_cache_get(
                self.run_id, key, held_version, held_checksum, view.version,
            )
            if cached is None:
                return None
            frame = self._serve_cached(cached["cid"])
            if frame is not None and not self._frame_matches(frame, view):
                self._bump("evl_cache_stale")
                frame = None
            if frame is None:
                return None
            if clone_view is not None:
                self._bump("evl_slot_clones_avoided")
            self._bump("evl_cache_hits")
            self._bump("evl_consolidated_served")
            return ServeItem(
                wire_key=key, kind="patch", cid=str(cached["cid"]),
                base_version=int(held_version),
                new_version=int(view.version),
                new_checksum=str(view.checksum), nbytes=len(frame),
                payload=frame,
            )

        hit = _lookup_cached()
        if hit is not None:
            return hit

        sf_key = (
            "cons", key, int(held_version), str(held_checksum),
            int(view.version), str(view.checksum),
        )
        with self._build_cv:
            waited = False
            while sf_key in self._building_frames:
                waited = True
                self._build_cv.wait(timeout=2.0)
            if waited:
                self._bump("evl_build_singleflight_coalesced")
                hit = _lookup_cached()
                if hit is not None:
                    return hit
            self._building_frames.add(sf_key)
        try:
            hit = _lookup_cached()
            if hit is not None:
                return hit
            slots = self._encode_slots if bounded else None
            if slots is not None and not slots.acquire(blocking=False):
                return _ENCODE_BUSY
            try:
                cons_est_bytes = max(
                    1,
                    int(getattr(view, "code_numel", 0) or 0) * 3
                    + int(getattr(view, "alpha_numel", 0) or 0) * 4
                    + int(getattr(view, "carry_numel", 0) or 0) * 4
                    + int(getattr(view, "contributor_numel", 0) or 0) * 8,
                )
                with self._reserve_build_memory(cons_est_bytes):
                    full_view = clone_view() if clone_view is not None else view
                    if full_view is None:
                        return None
                    view = full_view
                    old_codes = self._reconstruct(key, held_version, held_checksum)
                    if old_codes is None:
                        return None
                    _torch, _decode, encode = _codec()
                    try:
                        encoded = encode(
                            old_codes, view.codes, view.alphas, view.carry, kind="patch",
                            base_version=int(held_version), new_version=int(view.version),
                            scale_version=int(view.scale_version),
                            scale_rows=view.scale_rows,
                            contribution_sequences=view.contribution_sequences,
                            restart_after_apply=False,
                        )
                    except Exception as exc:  # noqa: BLE001 - codec refusal
                        self._bump("evl_apply_failures")
                        logger.error(
                            "EVL consolidation encode failed %s/%s v%s->v%s: %s",
                            self.run_id, key, held_version, view.version, exc,
                        )
                        return None
                    finally:
                        del old_codes
                    if encoded.state_checksum != view.checksum:
                        self._bump("evl_apply_failures")
                        logger.error(
                            "EVL consolidation checksum mismatch %s/%s v%s->v%s",
                            self.run_id, key, held_version, view.version,
                        )
                        return None
                    artifact = ExpertStateArtifact.create(
                        run_id=self.run_id, membership_epoch=int(view.membership_epoch),
                        key=view.key, kind="patch", codec=_CODEC,
                        base_version=int(held_version), new_version=int(view.version),
                        update_id=f"evl-cons-{held_version}-{view.version}-{view.lsn}",
                        source_step=int(view.source_step),
                        activation_step=int(view.activation_step),
                        base_checksum=str(held_checksum), new_checksum=str(view.checksum),
                        payload=encoded.payload,
                        last_restart_version=int(view.last_restart_version),
                        fold_cadence=view.fold_cadence,
                        fleet_fold_clock=view.fleet_fold_clock,
                        restart_rewarm_steps=view.restart_rewarm_steps,
                        writer_term=int(view.writer_term),
                        assignment_revision=int(view.assignment_revision),
                        lineage_epoch=int(getattr(view, "lineage_epoch", 0)),  # Review round-11: consolidations carry the owner's lineage
                    )
                    frame = artifact.to_bytes()
                    cid = self.store.blobs.put(frame)
                    self._frame_cache.put(cid, frame)
                    self.store.evl_cache_put(
                        self.run_id, key, held_version, held_checksum, view.version, cid,
                        len(frame), time.time(), payload=frame,
                    )
                    self._bump("evl_consolidated_served")
                    return ServeItem(
                        wire_key=key, kind="patch", cid=cid, base_version=int(held_version),
                        new_version=int(view.version), new_checksum=str(view.checksum),
                        nbytes=len(frame), payload=frame,
                    )
            finally:
                if slots is not None:
                    slots.release()
        finally:
            with self._build_cv:
                self._building_frames.discard(sf_key)
                self._build_cv.notify_all()

    def _reconstruct(self, key: str, version: int, checksum: str):
        """Codes at ``version`` whose checksum equals ``checksum``, or None:
        nearest retained snapshot <= version, then logged rows in order
        (keyframes re-root, chaining patches apply) up to ``version``."""
        torch, decode, _encode = _codec()
        snapshots = self.store.evl_snapshots(self.run_id, key)
        base = next(
            (s for s in snapshots if int(s["version"]) <= int(version)), None
        )
        if base is None:
            return None
        loaded = self._decode_snapshot(base)
        if loaded is None:
            return None
        artifact, decoded = loaded
        cur_version = int(artifact.manifest.new_version)
        cur_checksum = str(decoded.state_checksum)
        codes = decoded.codes
        if cur_version < int(version):
            rows = self.store.evl_rows(
                self.run_id, wire_key=key, min_version=cur_version,
            )
            for row in rows:
                if int(row["new_version"]) > int(version):
                    break
                if cur_version == int(version):
                    break
                if str(row["cid"]) == str(base["cid"]):
                    continue  # the snapshot's own keyframe row
                try:
                    if row["kind"] == "keyframe":
                        if int(row["new_version"]) < cur_version:
                            continue
                        frame = self.store.blobs.get(row["cid"])
                        art = ExpertStateArtifact.from_bytes(frame)
                        dec = decode(
                            art.payload, torch.empty(0, dtype=torch.int8),
                            expected_kind="keyframe", expected_base_version=-1,
                            expected_new_version=int(row["new_version"]),
                            expected_state_checksum=str(row["new_checksum"]),
                            device="cpu",
                        )
                    else:
                        if (
                            int(row["base_version"]) != cur_version
                            or str(row["base_checksum"]) != cur_checksum
                        ):
                            continue
                        frame = self.store.blobs.get(row["cid"])
                        art = ExpertStateArtifact.from_bytes(frame)
                        dec = decode(
                            art.payload, codes, expected_kind="patch",
                            expected_base_version=cur_version,
                            expected_new_version=int(row["new_version"]),
                            expected_state_checksum=str(row["new_checksum"]),
                            device="cpu",
                        )
                except Exception as exc:  # noqa: BLE001 - unusable row
                    self._bump("evl_apply_failures")
                    logger.error(
                        "EVL reconstruct %s/%s row lsn %s unusable: %s",
                        self.run_id, key, row["lsn"], exc,
                    )
                    return None
                codes = dec.codes
                cur_version = int(row["new_version"])
                cur_checksum = str(dec.state_checksum)
        if cur_version != int(version) or cur_checksum != str(checksum):
            return None
        return codes

    def materialize_head(self, key: str, *, minimum_order=None):
        """Serve an absolute from the verified snapshot/patch replica bank.

        No owner RPC or genesis fallback. Clone one key under the bank lock,
        encode outside it, and reuse the existing retention-bounded cache.
        """
        _require_legacy_evl(authorized=getattr(self, '_legacy_expert_lane_authorized', False))
        with self._lock:
            slot = self._slots.get(str(key))
            if slot is None or self._parked.get(str(key)):
                return None
            if minimum_order is not None and slot.order_key() < tuple(minimum_order):
                return None
        view = self._hydrate_slot(str(key), clone=True)
        if view is None:
            return None
        # Materialization is optional catch-up work, never permission to
        # consume the relay's last disk space. Bound the additional frame
        # conservatively before encoding; existing cache retention still owns
        # lifecycle. Concurrent training writes retain their own guards.
        import shutil
        reserve = max(0, int(os.environ.get("MESH_EVL_MATERIALIZE_RESERVE_BYTES", str(1 << 30))))
        estimate = (sum(t.numel() * t.element_size() for t in
                        (view.codes, view.alphas, view.carry, view.contribution_sequences)) + (1 << 20))
        if shutil.disk_usage(self.store.blobs.root).free < reserve + estimate:
            self._bump("evl_materialize_disk_refused")
            return None
        item = self._absolute(str(key), view)
        if item is None:
            return None
        fields = keyframe_head_fields_from_frame(item.payload, verify_nested_decode=True)
        if fields is None:
            raise RuntimeError("materialized absolute failed nested verification")
        self.store.put_keyframe_head(self.run_id, item.payload, fields, time.time())
        # Include the actual tail: a concurrent advance is not a complete cut.
        return self.store.get_keyframe_head(self.run_id, str(key))

    def _absolute(
        self, key: str, view: _Slot | _SlotMeta, *, bounded: bool = False,
        clone_view: Callable | None = None,
    ) -> ServeItem | None | object:
        """The tail absolute of ``view``: the memoized / snapshot / cached
        blob when one matches, else a fresh encode. ``bounded`` (plan):
        the encode needs a free relay encode slot, or ``_ENCODE_BUSY``."""
        frame = None
        cid = None
        identity = (int(view.lsn), int(view.version), str(view.checksum))
        memo = self._absolute_memo.get(key)
        if memo is not None and memo[0] == identity:
            frame = self._serve_cached(memo[1])
            if frame is not None and self._frame_matches(frame, view):
                cid = memo[1]
                self._bump("evl_absolute_memo_hits")
            else:
                frame = None
        snapshots = (
            self.store.evl_snapshots(self.run_id, key) if frame is None else None
        )
        if (
            snapshots
            and int(snapshots[0]["version"]) == view.version
            and str(snapshots[0]["checksum"]) == view.checksum
        ):
            frame = self._serve_cached(snapshots[0]["cid"])
            if frame is not None and not self._frame_matches(frame, view):
                # A snapshot stamped under an authority the slot no longer
                # holds (a same-content lineage advance, a legacy peer's
                # lineage-0 absolute): re-encode from the bank (Review
                # rounds 11/15).
                self._bump("evl_snapshot_stale_authority")
                frame = None
            if frame is not None:
                cid = str(snapshots[0]["cid"])
                self._bump("evl_snapshot_hits")
        if frame is None:
            # Absolute cache row: from_version -1 / from_checksum "" keyed
            # to this tail, so repeats hit the blob without perturbing the
            # snapshot ladder (a tail snapshot at a non-cadence version
            # would evict an older retained one and shrink the window
            # consolidations can be served from).
            cached = self.store.evl_cache_get(
                self.run_id, key, -1, "", view.version,
            )
            if cached is not None:
                frame = self._serve_cached(cached["cid"])
                if frame is not None and not self._frame_matches(frame, view):
                    self._bump("evl_cache_stale")
                    frame = None
                if frame is not None:
                    cid = str(cached["cid"])
                    self._bump("evl_cache_hits")
        if frame is not None:
            if clone_view is not None:
                self._bump("evl_slot_clones_avoided")
        if frame is None:
            sf_key = ("abs", key, int(view.version), str(view.checksum))
            with self._build_cv:
                waited = False
                while sf_key in self._building_frames:
                    waited = True
                    self._build_cv.wait(timeout=2.0)
                if waited:
                    self._bump("evl_build_singleflight_coalesced")
                    memo2 = self._absolute_memo.get(key)
                    if memo2 is not None and memo2[0] == identity:
                        f2 = self._serve_cached(memo2[1])
                        if f2 is not None and self._frame_matches(f2, view):
                            frame = f2
                            cid = memo2[1]
                            self._bump("evl_absolute_memo_hits")
                            if clone_view is not None:
                                self._bump("evl_slot_clones_avoided")
                    if frame is None:
                        c2 = self.store.evl_cache_get(
                            self.run_id, key, -1, "", view.version,
                        )
                        if c2 is not None:
                            f2 = self._serve_cached(c2["cid"])
                            if f2 is not None and self._frame_matches(f2, view):
                                frame = f2
                                cid = str(c2["cid"])
                                self._bump("evl_cache_hits")
                                if clone_view is not None:
                                    self._bump("evl_slot_clones_avoided")
                if frame is None:
                    self._building_frames.add(sf_key)
            if frame is None:
                try:
                    slots = self._encode_slots if bounded else None
                    if slots is not None and not slots.acquire(blocking=False):
                        return _ENCODE_BUSY
                    build_started = time.monotonic()
                    try:
                        full_view = clone_view() if clone_view is not None else view
                        if full_view is None:
                            return None
                        try:
                            frame = self._encode_absolute(full_view)
                        except Exception as exc:  # noqa: BLE001 - codec refusal
                            self._bump("evl_apply_failures")
                            logger.error(
                                "EVL absolute encode failed %s/%s v%s: %s",
                                self.run_id, key, full_view.version, exc,
                            )
                            return None
                        cid = self.store.blobs.put(frame)
                        self._frame_cache.put(cid, frame)
                        self.store.evl_cache_put(
                            self.run_id, key, -1, "", full_view.version, cid, len(frame),
                            time.time(), payload=frame,
                        )
                        view = full_view
                        identity = (int(view.lsn), int(view.version), str(view.checksum))
                        self._absolute_memo[key] = (identity, str(cid))
                    finally:
                        if slots is not None:
                            slots.release()
                    self._absolute_build.s = (
                        getattr(self._absolute_build, "s", 0.0)
                        + time.monotonic() - build_started
                    )
                finally:
                    with self._build_cv:
                        self._building_frames.discard(sf_key)
                        self._build_cv.notify_all()
        self._absolute_memo[key] = (identity, str(cid))
        self._bump("evl_absolutes_served")
        return ServeItem(
            wire_key=key, kind="keyframe", cid=str(cid), base_version=-1,
            new_version=int(view.version), new_checksum=str(view.checksum),
            nbytes=len(frame), payload=frame,
        )


# ---------------------------------------------------------------------------
# Simulation adapter (tests/runtime/test_expert_log_sim.py, MESH_TEST_REAL_EVL=1)
# ---------------------------------------------------------------------------


class SimAdapter:
    """Run the ops simulation harness against the REAL ExpertVersionLog.

    The harness speaks a toy frame format (JSON manifest + body: a 64-trit
    code list for keyframes, a position/value flip list for patches;
    checksum = blake2b-8 over ``bytes(c + 1)``). This adapter re-encodes
    every toy frame as a real MEXP1/FRS2 artifact (one alpha, no carry,
    one contributor) before it enters the log, and converts every served
    real item back into a toy frame the sim consumer can verify. Patches
    whose toy base is not known yet are held here until a frame produces
    those codes (the harness replays shuffled / reversed / lossy orders),
    exactly mirroring the log's own gap parking one layer up. Synchronous
    by construction: ``plan``/``root``/``tail`` wait for the applier.
    """

    _ALPHAS = None
    _WAIT_S = 10.0

    def __init__(self, run_id: str = "sim", *, store_dir: str | None = None) -> None:
        import tempfile

        from mesh.runtime.backbone.store import BackboneStore

        self.run_id = str(run_id)
        self._dir = store_dir or tempfile.mkdtemp(prefix="evl-sim-")
        self.store = BackboneStore(os.path.join(self._dir, "state.db"))
        self.log = ExpertVersionLog(self.run_id, self.store, journal=False)
        self.log.start()
        # toy checksum -> codes (list[int]); real checksum <-> toy checksum
        self._codes_by_toy: dict[str, list[int]] = {}
        self._real_by_toy: dict[str, str] = {}
        self._toy_by_real: dict[str, str] = {}
        # toy patches waiting for their base codes: key -> list[(manifest, body)]
        self._pending: dict[str, list[tuple[dict, list]]] = {}
        self._releasing = False

    # ----------------------------------------------------------- toy codec --
    @staticmethod
    def _toy_checksum(codes) -> str:
        import hashlib

        return hashlib.blake2b(
            bytes((int(c) + 1) for c in codes), digest_size=8
        ).hexdigest()

    @staticmethod
    def _toy_frame(manifest: dict, body) -> bytes:
        return json.dumps({"manifest": manifest, "body": body}, sort_keys=True).encode()

    @staticmethod
    def _parse_toy(frame: bytes) -> tuple[dict, object] | None:
        try:
            doc = json.loads(bytes(frame).decode())
            return dict(doc["manifest"]), doc["body"]
        except Exception:  # noqa: BLE001 - not a toy frame
            return None

    def _tensors(self):
        torch, _decode, _encode = _codec()
        if SimAdapter._ALPHAS is None:
            SimAdapter._ALPHAS = (
                torch.tensor([1.0], dtype=torch.float32),
                torch.empty(0, dtype=torch.bfloat16),
                torch.full((1,), -1, dtype=torch.int64),
            )
        return torch, SimAdapter._ALPHAS

    def _remember(self, codes: list[int]) -> tuple[str, str]:
        """Record codes under both checksums; returns (toy, real)."""
        from mesh.runtime.federated_relora_state import (
            federated_expert_state_checksum,
        )

        torch, (alphas, carry, _seqs) = self._tensors()
        toy = self._toy_checksum(codes)
        real = self._real_by_toy.get(toy)
        if real is None:
            real = federated_expert_state_checksum(
                torch.tensor(codes, dtype=torch.int8), alphas, carry,
                scale_version=0,
            )
            self._real_by_toy[toy] = real
            self._toy_by_real[real] = toy
            self._codes_by_toy[toy] = list(int(c) for c in codes)
        return toy, real

    # --------------------------------------------------------------- append --
    def append(self, frame: bytes, *, composer_id: int = 0):
        parsed = self._parse_toy(frame)
        if parsed is None:
            return None
        manifest, body = parsed
        result = self._append_toy(manifest, body, composer_id)
        return result

    def _append_toy(self, manifest: dict, body, composer_id: int):
        key = str(manifest["wire_key"])
        kind = str(manifest["kind"])
        if kind == "keyframe":
            codes = [int(c) for c in body]
            base_codes = None
        else:
            base = self._codes_by_toy.get(str(manifest["base_checksum"]))
            if base is None:
                # Base unknown yet (out-of-order replay): hold until some
                # frame produces those codes.
                self._pending.setdefault(key, []).append((manifest, body))
                return manifest
            base_codes = base
            codes = list(base)
            for pos, val in body:
                codes[int(pos)] = int(val)
        real_frame = self._real_frame(manifest, codes, base_codes)
        accepted, entry, _reason = self.log.append(
            real_frame, composer_id=int(composer_id)
        )
        # Codes are now known under their toy checksum whatever the log
        # decided (a refused zombie still teaches nothing new; a duplicate
        # or an accepted frame does).
        toy_new, _real_new = self._remember(codes)
        if not self._releasing:
            self._release_pending(key)
        return entry if accepted else None

    def _release_pending(self, key: str) -> None:
        """Convert+append every held toy patch whose base is now known,
        chaining (v+1 unlocks v+2 ...). Non-reentrant: nested appends do
        not re-enter this loop; the outer loop repeats until no progress."""
        self._releasing = True
        try:
            progressed = True
            while progressed:
                progressed = False
                pending = self._pending.get(key) or []
                for item in list(pending):
                    manifest, body = item
                    if str(manifest["base_checksum"]) in self._codes_by_toy:
                        pending.remove(item)
                        self._append_toy(manifest, body, 0)
                        progressed = True
                if not self._pending.get(key):
                    self._pending.pop(key, None)
        finally:
            self._releasing = False

    def _real_frame(self, manifest: dict, codes: list[int], base_codes) -> bytes:
        from mesh.runtime.federated_relora_state import (
            encode_federated_expert_state,
        )

        torch, (alphas, carry, seqs) = self._tensors()
        kind = str(manifest["kind"])
        key = _key_from_wire(str(manifest["wire_key"]))
        if key is None:
            raise ValueError(f"unparseable wire key {manifest['wire_key']!r}")
        new = torch.tensor(codes, dtype=torch.int8)
        if kind == "keyframe":
            old = new
            base_version = -1
            base_real = ""
        else:
            old = torch.tensor(base_codes, dtype=torch.int8)
            base_version = int(manifest["base_version"])
            _toy_b, base_real = self._remember(base_codes)
        encoded = encode_federated_expert_state(
            old, new, alphas, carry, kind=kind, base_version=base_version,
            new_version=int(manifest["new_version"]), scale_version=0,
            contribution_sequences=seqs,
        )
        toy_new, _real_new = self._remember(codes)
        span_jump = (
            kind == "patch"
            and int(manifest["new_version"]) != int(manifest["base_version"]) + 1
        )
        update_id = (
            f"evl-cons-{base_version}-{int(manifest['new_version'])}-sim-{toy_new}"
            if span_jump
            else f"sim-{kind}-v{int(manifest['new_version'])}-{toy_new}"
        )
        artifact = ExpertStateArtifact.create(
            run_id=self.run_id, membership_epoch=0, key=key, kind=kind,
            codec=_CODEC, base_version=base_version,
            new_version=int(manifest["new_version"]),
            update_id=update_id,
            source_step=0, activation_step=0, base_checksum=base_real,
            new_checksum=encoded.state_checksum, payload=encoded.payload,
            writer_term=int(manifest.get("writer_term", 0)),
        )
        return artifact.to_bytes()

    # ----------------------------------------------------------------- read --
    def _settle(self) -> None:
        last = self.log.last_lsn()
        if last:
            self.log.wait_applied(last, self._WAIT_S)

    def root(self) -> str:
        self._settle()
        return self.log.root()

    def tail(self, key: str):
        self._settle()
        held = self.log.tail().get(str(key))
        if held is None:
            return None
        version, real = held
        toy = self._toy_by_real.get(real)
        if toy is None:
            return None
        return int(version), toy

    def plan(self, have, *, want_all: bool = False):
        self._settle()
        have = list(have)
        # A consumer holding NOTHING is a joiner: the harness's genesis sync
        # is plan([]) and expects every key's absolute.
        want_all = bool(want_all) or not have
        real_have = []
        for wire_key, version, toy_checksum in have:
            real_have.append((
                str(wire_key), int(version),
                self._real_by_toy.get(str(toy_checksum), ""),
            ))
        items, _truncated = self.log.plan(
            real_have, want_all=want_all, jump_patches=True,
            max_bytes=1 << 40,
        )
        out = []
        for item in items:
            toy = self._toy_item(item)
            if toy is not None:
                out.append(toy)
        return out

    def _toy_item(self, item: ServeItem):
        from mesh.runtime.federated_relora_state import (
            decode_federated_expert_state,
        )

        torch, (_alphas, _carry, _seqs) = self._tensors()
        artifact = ExpertStateArtifact.from_bytes(item.payload)
        manifest = artifact.manifest
        if manifest.kind == "keyframe":
            decoded = decode_federated_expert_state(
                artifact.payload, torch.empty(0, dtype=torch.int8),
                expected_kind="keyframe", expected_base_version=-1,
                expected_new_version=int(manifest.new_version),
                expected_state_checksum=str(manifest.new_checksum),
                device="cpu",
            )
            codes = [int(c) for c in decoded.codes.tolist()]
            toy_new, _ = self._remember(codes)
            toy_manifest = {
                "wire_key": manifest.key.wire_key, "kind": "keyframe",
                "base_version": -1, "new_version": int(manifest.new_version),
                "base_checksum": "", "new_checksum": toy_new,
                "writer_term": int(manifest.writer_term),
            }
            body = codes
        else:
            base_toy = self._toy_by_real.get(str(manifest.base_checksum))
            base = self._codes_by_toy.get(base_toy) if base_toy else None
            if base is None:
                return None
            decoded = decode_federated_expert_state(
                artifact.payload, torch.tensor(base, dtype=torch.int8),
                expected_kind="patch",
                expected_base_version=int(manifest.base_version),
                expected_new_version=int(manifest.new_version),
                expected_state_checksum=str(manifest.new_checksum),
                device="cpu",
            )
            codes = [int(c) for c in decoded.codes.tolist()]
            toy_new, _ = self._remember(codes)
            toy_manifest = {
                "wire_key": manifest.key.wire_key, "kind": "patch",
                "base_version": int(manifest.base_version),
                "new_version": int(manifest.new_version),
                "base_checksum": base_toy, "new_checksum": toy_new,
                "writer_term": int(manifest.writer_term),
            }
            body = [(i, codes[i]) for i in range(len(base)) if base[i] != codes[i]]
        payload = self._toy_frame(toy_manifest, body)
        return ServeItem(
            wire_key=item.wire_key, kind=item.kind, cid=item.cid,
            base_version=int(item.base_version), new_version=int(item.new_version),
            new_checksum=toy_manifest["new_checksum"], nbytes=len(payload),
            payload=payload,
        )

    def close(self) -> None:
        try:
            self.log.close()
        finally:
            try:
                self.store.close()
            except Exception:  # noqa: BLE001
                pass
