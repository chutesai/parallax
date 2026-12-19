"""Non-blocking, byte-bounded transport for authoritative expert state.

The learner-facing contract is intentionally small:

* owners publish immutable, content-verified patch or keyframe artifacts;
* a step-clock token bucket admits bytes without stalling a learner step;
* receivers prepare artifacts off the step path and activate them only at a
  safe model boundary;
* late receivers keep using their previous immutable version and repair from
  a bounded patch chain or keyframe.

The module is transport-agnostic. ``send`` can target the authenticated Mesh
HTTP service, an object store, or an in-process qualification harness.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import hashlib
import heapq
import json
import math
import struct
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field

from mesh.runtime.deferred_transport import DeferredTransport


_MAGIC = b"MEXP1\0"
_FRAME_HEADER = struct.Struct("<6sI")
_KINDS = frozenset({"patch", "keyframe"})



def _safe_print(*args, **kwargs) -> None:
    """Diagnostics never interrupt bookkeeping (r33 round 15/16)."""
    import builtins as _builtins
    try:
        _builtins.print(*args, **kwargs)
    except Exception:  # noqa: BLE001
        pass


def _bump_metric(metrics, name: str, value: float = 1.0) -> None:
    """r33 round 20: a metric write never decides an outcome (receiver side)."""
    try:
        metrics[name] = metrics.get(name, 0.0) + float(value)
    except Exception:  # noqa: BLE001
        pass


class CommittedInstallError(RuntimeError):
    """Raised by an installer AFTER the bank committed the install(s) when
    the post-commit bookkeeping failed (Review round-14 P1): the receiver
    must NOT roll its bookkeeping back -- the bytes are in the bank -- it
    records the error and keeps the activation."""

    committed = True


# --- Exception retention (b129 OOM root cause) ------------------------------
# A caught exception's __traceback__ references every frame between the raise
# and the handler, and each frame's locals (prepared cohorts, the merged
# install copy). Storing the exception in a local of a frame on that
# traceback (`_apply_error = error`, `_first_error = error`, `raise ... from
# error`) makes a reference cycle that only a full gen-2 collection frees:
# ~0.92 GB of GPU tensors per failed 256-member cohort on b129. Rule for the
# install path: a caught exception is reduced to an `InstallErrorRecord`
# (strings and ints) and `scrub_exception`-ed before its handler ends.


@dataclass(frozen=True)
class InstallErrorRecord:
    """Frame-free, tensor-free record of a caught install/prepare error.

    ``repr(record)`` is the original ``repr(error)``, so recorded strings are
    unchanged. ``committed`` / ``failed_members`` carry what the rollback
    needs from the error.
    """

    text: str
    type_name: str
    committed: bool = False
    failed_members: int | None = None

    def __repr__(self) -> str:
        return self.text

    __str__ = __repr__


def scrub_exception(error: BaseException | None) -> None:
    """Drop every traceback (and clear its finished frames) along the
    exception's cause/context chain, so nothing the raising frames held stays
    reachable from the exception object. Frames still executing (the
    handler's own stack) are skipped by ``traceback.clear_frames``. Never
    raises."""
    import traceback as _traceback

    seen: set[int] = set()
    stack = [error]
    while stack:
        exc = stack.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        try:
            tb = exc.__traceback__
            if tb is not None:
                try:
                    _traceback.clear_frames(tb)
                except Exception:  # noqa: BLE001
                    pass
                exc.__traceback__ = None
            stack.append(exc.__cause__)
            stack.append(exc.__context__)
            for sub in getattr(exc, "exceptions", None) or ():
                if isinstance(sub, BaseException):
                    stack.append(sub)
        except Exception:  # noqa: BLE001
            continue


def detach_exception_frames(error: BaseException | None) -> None:
    """For an exception that must be SURFACED later (re-raised on another
    thread, chained as a cause): clear the locals of every finished frame on
    its cause/context chain but keep the traceback objects, so it still
    prints with file/line information while retaining no tensors. Frames
    still executing are skipped by ``traceback.clear_frames``. Never
    raises."""
    import traceback as _traceback

    seen: set[int] = set()
    stack = [error]
    while stack:
        exc = stack.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        try:
            if exc.__traceback__ is not None:
                _traceback.clear_frames(exc.__traceback__)
            stack.append(exc.__cause__)
            stack.append(exc.__context__)
        except Exception:  # noqa: BLE001
            continue


def install_error_record(error: BaseException) -> InstallErrorRecord:
    """Reduce ``error`` to an `InstallErrorRecord` and scrub it (see above)."""
    try:
        text = repr(error)
    except Exception:  # noqa: BLE001
        text = f"<{type(error).__name__}: unrepresentable>"
    failed_members = getattr(error, "failed_members", None)
    record = InstallErrorRecord(
        text=text,
        type_name=type(error).__name__,
        committed=bool(getattr(error, "committed", False)),
        failed_members=None if failed_members is None else int(failed_members),
    )
    scrub_exception(error)
    return record


# Process-wide failed-cohort count (every receiver), for the per-rank memory
# log line (cuda_memory_guard): a leak source visible next to the bytes.
_PROCESS_FAILED_COHORTS = 0


def process_failed_cohorts() -> int:
    return int(_PROCESS_FAILED_COHORTS)


class _BatchPin:
    """Shared by the members of one coalesced prepare (their tensors are
    views of one batch storage): the batch holds ``size`` slots until its
    last live member handle is released."""

    __slots__ = ("size", "live")

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self.live = 0


class _RollbackMember:
    """What a rollback log keeps of a selected install: its manifest only.
    The prepared value (GPU tensors) must never outlive the poll through a
    retained rollback obligation."""

    __slots__ = ("manifest",)

    def __init__(self, manifest) -> None:
        self.manifest = manifest

    @property
    def artifact(self) -> "_RollbackMember":
        return self


class ExpertStateError(ValueError):
    """Raised when an expert-state artifact or version chain is invalid."""


@dataclass(frozen=True, order=True)
class ExpertStateKey:
    layer_index: int
    expert_id: int

    @property
    def wire_key(self) -> str:
        return f"moe{self.layer_index}.expert{self.expert_id}"


@dataclass(frozen=True)
class ExpertStateManifest:
    run_id: str
    membership_epoch: int
    key: ExpertStateKey
    kind: str
    codec: str
    base_version: int
    new_version: int
    update_id: str
    source_step: int
    activation_step: int
    base_checksum: str
    new_checksum: str
    payload_bytes: int
    payload_sha256: str
    # Highest ReLoRA restart boundary at or below new_version (0 = none).
    # Carried on EVERY artifact -- patches AND repair keyframes -- so a node
    # that missed the flagged boundary artifact still executes the restart
    # at its next install (Review restart review, Q1: a one-shot boolean
    # cannot repair missed boundaries). Receivers keep a durable per-key
    # `restart_applied` watermark and restart whenever this exceeds it.
    last_restart_version: int = 0
    restart_rewarm_steps: int = 0  # 0: legacy; otherwise owner-pinned length for this boundary
    fold_cadence: dict | None = None
    fleet_fold_clock: dict | None = None
    # B5 ownership fencing (additive; defaults == identity era so legacy
    # frames parse unchanged): the writer term of the expert's logical
    # slot under the publisher's active assignment, and that assignment's
    # revision. Receivers drop frames whose term is BELOW the slot's
    # current term — the zombie-owner fence token; a fake version bump
    # cannot forge it because terms only advance through assignment CAS.
    writer_term: int = 0
    assignment_revision: int = 0
    # Lineage epoch (start022 postmortem, 2026-09-09): bumped by the OWNER
    # when it resets a key's lineage (a keyframe at head+1 published with
    # a higher epoch, forced head restart). Receivers adopt a keyframe
    # whose epoch is strictly above the one they hold unconditionally,
    # discarding pending evidence, poison and repair debt for the key;
    # same-epoch same-version conflicts stay refused. 0 = legacy frames.
    lineage_epoch: int = 0

    def __post_init__(self) -> None:
        if not self.run_id or not self.update_id or not self.codec:
            raise ExpertStateError("artifact run, update, and codec ids must be non-empty")
        if self.membership_epoch < 0:
            raise ExpertStateError("membership epoch must be non-negative")
        if self.key.layer_index < 0 or self.key.expert_id < 0:
            raise ExpertStateError("expert-state coordinates must be non-negative")
        if self.kind not in _KINDS:
            raise ExpertStateError(f"unsupported expert-state artifact kind {self.kind!r}")
        if not (0 <= int(self.last_restart_version) <= int(self.new_version)):
            raise ExpertStateError(
                "last_restart_version must lie in [0, new_version]"
            )
        if self.restart_rewarm_steps < 0:
            raise ExpertStateError("restart_rewarm_steps must be non-negative")
        if int(self.writer_term) < 0 or int(self.assignment_revision) < 0:
            raise ExpertStateError(
                "writer_term/assignment_revision must be non-negative"
            )
        if int(self.lineage_epoch) < 0:
            raise ExpertStateError("lineage_epoch must be non-negative")
        if self.base_version < -1 or self.new_version <= self.base_version:
            raise ExpertStateError("artifact versions must advance")
        if self.kind == "patch" and self.base_version < 0:
            raise ExpertStateError("a patch requires a concrete base version")
        if self.source_step < 0 or self.activation_step < self.source_step:
            raise ExpertStateError("artifact activation cannot precede its source step")
        if self.payload_bytes < 0:
            raise ExpertStateError("artifact payload length must be non-negative")
        if len(self.payload_sha256) != 64:
            raise ExpertStateError("artifact payload SHA-256 is malformed")
        if not self.new_checksum:
            raise ExpertStateError("artifact target checksum must be non-empty")
        if self.kind == "patch" and not self.base_checksum:
            raise ExpertStateError("a patch requires a base checksum")

    @property
    def idempotency_key(self) -> str:
        # Term suffix only when fenced (term > 0): pre-promotion keys stay
        # byte-identical to every in-flight dedup cache; post-promotion the
        # term makes a new-term frame never alias a consumed old-term row.
        suffix = f":t{int(self.writer_term)}" if int(self.writer_term) else ""
        if int(self.lineage_epoch):
            suffix += f":l{int(self.lineage_epoch)}"
        return (
            f"{self.run_id}:{self.membership_epoch}:{self.key.wire_key}:"
            f"{self.base_version}:{self.new_version}:{self.update_id}"
            f"{suffix}"
        )

    def to_wire_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["key"] = asdict(self.key)
        return result

    @classmethod
    def from_wire_dict(cls, value: Mapping[str, object]) -> "ExpertStateManifest":
        key = value.get("key")
        if not isinstance(key, Mapping):
            raise ExpertStateError("artifact manifest is missing its expert key")
        return cls(
            run_id=str(value["run_id"]),
            membership_epoch=int(value["membership_epoch"]),
            key=ExpertStateKey(
                layer_index=int(key["layer_index"]),
                expert_id=int(key["expert_id"]),
            ),
            kind=str(value["kind"]),
            codec=str(value["codec"]),
            base_version=int(value["base_version"]),
            new_version=int(value["new_version"]),
            update_id=str(value["update_id"]),
            source_step=int(value["source_step"]),
            activation_step=int(value["activation_step"]),
            base_checksum=str(value["base_checksum"]),
            new_checksum=str(value["new_checksum"]),
            payload_bytes=int(value["payload_bytes"]),
            payload_sha256=str(value["payload_sha256"]),
            last_restart_version=int(value.get("last_restart_version", 0)),
            restart_rewarm_steps=int(value.get("restart_rewarm_steps", 0)),
            fold_cadence=value.get("fold_cadence"),
            fleet_fold_clock=value.get("fleet_fold_clock"),
            writer_term=int(value.get("writer_term", 0)),
            assignment_revision=int(value.get("assignment_revision", 0)),
            lineage_epoch=int(value.get("lineage_epoch", 0)),
        )


def active_state_root(
    pairs, *, header: bytes = b"mesh-evl-active-state-v1"
) -> str:
    """EXPERT_VERSION_LOG.md §3.1/§3.4 root digest over (wire_key -> version,
    checksum). ONE definition shared by consumers (receiver.root()) and relays
    (ExpertVersionLog.root()) so the short-circuit compares like with like.

    ``pairs`` is an iterable of (wire_key: str, version: int, checksum: str).
    Leaf = blake2b-256 of "<version>:<checksum>"; tree = the tracker's
    MerkleRootBook over wire_key-sorted leaves, header-bound.
    """
    import hashlib as _hashlib

    from mesh.tracker.roots import DIGEST_BYTES, MerkleRootBook

    book = MerkleRootBook(header=bytes(header))
    for wire_key, version, checksum in pairs:
        leaf = _hashlib.blake2b(
            f"{int(version)}:{checksum}".encode("utf-8"),
            digest_size=DIGEST_BYTES,
        ).digest()
        book.update_leaf(str(wire_key), leaf)
    return book.root()


@dataclass(frozen=True)
class ExpertStateArtifact:
    manifest: ExpertStateManifest
    payload: bytes

    def __post_init__(self) -> None:
        payload = bytes(self.payload)
        object.__setattr__(self, "payload", payload)
        if len(payload) != self.manifest.payload_bytes:
            raise ExpertStateError("artifact payload length does not match its manifest")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != self.manifest.payload_sha256:
            raise ExpertStateError("artifact payload checksum mismatch")

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        membership_epoch: int,
        key: ExpertStateKey,
        kind: str,
        codec: str,
        base_version: int,
        new_version: int,
        update_id: str,
        source_step: int,
        activation_step: int,
        base_checksum: str,
        new_checksum: str,
        payload: bytes,
        last_restart_version: int = 0,
        restart_rewarm_steps: int = 0,
        fold_cadence: dict | None = None,
        fleet_fold_clock: dict | None = None,
        writer_term: int = 0,
        assignment_revision: int = 0,
        lineage_epoch: int = 0,
    ) -> "ExpertStateArtifact":
        raw = bytes(payload)
        return cls(
            manifest=ExpertStateManifest(
                run_id=run_id,
                membership_epoch=membership_epoch,
                key=key,
                kind=kind,
                codec=codec,
                base_version=base_version,
                new_version=new_version,
                update_id=update_id,
                source_step=source_step,
                activation_step=activation_step,
                base_checksum=base_checksum,
                new_checksum=new_checksum,
                payload_bytes=len(raw),
                payload_sha256=hashlib.sha256(raw).hexdigest(),
                last_restart_version=int(last_restart_version),
                restart_rewarm_steps=int(restart_rewarm_steps),
                fold_cadence=fold_cadence,
                fleet_fold_clock=fleet_fold_clock,
                writer_term=int(writer_term),
                assignment_revision=int(assignment_revision),
                lineage_epoch=int(lineage_epoch),
            ),
            payload=raw,
        )

    @property
    def wire_bytes(self) -> int:
        return len(self.to_bytes())

    def to_bytes(self) -> bytes:
        header = json.dumps(
            self.manifest.to_wire_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return _FRAME_HEADER.pack(_MAGIC, len(header)) + header + self.payload

    @classmethod
    def from_bytes(cls, frame: bytes) -> "ExpertStateArtifact":
        raw = bytes(frame)
        if len(raw) < _FRAME_HEADER.size:
            raise ExpertStateError("truncated expert-state frame")
        magic, header_bytes = _FRAME_HEADER.unpack_from(raw)
        if magic != _MAGIC:
            raise ExpertStateError("unsupported expert-state frame")
        payload_offset = _FRAME_HEADER.size + int(header_bytes)
        if payload_offset > len(raw):
            raise ExpertStateError("truncated expert-state manifest")
        try:
            decoded = json.loads(raw[_FRAME_HEADER.size : payload_offset])
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExpertStateError("invalid expert-state manifest JSON") from exc
        if not isinstance(decoded, Mapping):
            raise ExpertStateError("expert-state manifest must be an object")
        return cls(
            manifest=ExpertStateManifest.from_wire_dict(decoded),
            payload=raw[payload_offset:],
        )


class StepByteTokenBucket:
    """Deterministic step-clock byte admission with bounded burst credit."""

    def __init__(
        self,
        *,
        refill_bytes_per_step: float,
        capacity_bytes: int,
        borrow_bytes: int = 0,
        initial_step: int = 0,
        initially_full: bool = True,
    ) -> None:
        if refill_bytes_per_step <= 0.0 or not math.isfinite(refill_bytes_per_step):
            raise ValueError("byte-bucket refill must be finite and positive")
        if capacity_bytes < 1 or borrow_bytes < 0:
            raise ValueError("byte-bucket capacity must be positive and debt non-negative")
        if initial_step < 0:
            raise ValueError("byte-bucket initial step must be non-negative")
        self.refill_bytes_per_step = float(refill_bytes_per_step)
        self.capacity_bytes = int(capacity_bytes)
        self.borrow_bytes = int(borrow_bytes)
        self.last_step = int(initial_step)
        self.balance = float(capacity_bytes if initially_full else 0)
        self.admitted_bytes = 0
        self.deferred_offers = 0

    def refill(self, completed_step: int) -> None:
        completed_step = int(completed_step)
        if completed_step < self.last_step:
            raise ValueError("byte-bucket step cannot move backwards")
        elapsed = completed_step - self.last_step
        self.balance = min(
            float(self.capacity_bytes),
            self.balance + elapsed * self.refill_bytes_per_step,
        )
        self.last_step = completed_step

    def can_reserve(self, byte_count: int, *, completed_step: int) -> bool:
        self.refill(completed_step)
        return int(byte_count) <= self.balance + float(self.borrow_bytes)

    def reserve(self, byte_count: int, *, completed_step: int) -> bool:
        byte_count = int(byte_count)
        if byte_count < 0:
            raise ValueError("reserved byte count must be non-negative")
        if not self.can_reserve(byte_count, completed_step=completed_step):
            self.deferred_offers += 1
            return False
        self.balance -= float(byte_count)
        self.admitted_bytes += byte_count
        return True

    def state_dict(self) -> dict[str, float | int]:
        return {
            "refill_bytes_per_step": self.refill_bytes_per_step,
            "capacity_bytes": self.capacity_bytes,
            "borrow_bytes": self.borrow_bytes,
            "last_step": self.last_step,
            "balance": self.balance,
            "admitted_bytes": self.admitted_bytes,
            "deferred_offers": self.deferred_offers,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = (
            float(state["refill_bytes_per_step"]),
            int(state["capacity_bytes"]),
            int(state["borrow_bytes"]),
        )
        configured = (
            self.refill_bytes_per_step,
            self.capacity_bytes,
            self.borrow_bytes,
        )
        if expected != configured:
            raise ValueError("byte-bucket checkpoint configuration mismatch")
        self.last_step = int(state["last_step"])
        self.balance = float(state["balance"])
        self.admitted_bytes = int(state["admitted_bytes"])
        self.deferred_offers = int(state["deferred_offers"])
        if (
            self.last_step < 0
            or self.balance > self.capacity_bytes
            or self.balance < -self.borrow_bytes
        ):
            raise ValueError("invalid byte-bucket checkpoint state")


class WallClockByteTokenBucket:
    """Nonblocking real-time byte budget for a shared WAN service."""

    def __init__(
        self,
        *,
        refill_bytes_per_second: float,
        capacity_bytes: int,
        borrow_bytes: int = 0,
        initially_full: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            refill_bytes_per_second <= 0.0
            or not math.isfinite(refill_bytes_per_second)
        ):
            raise ValueError("wall-clock byte refill must be finite and positive")
        if capacity_bytes < 1 or borrow_bytes < 0:
            raise ValueError(
                "wall-clock byte capacity must be positive and debt non-negative"
            )
        self.refill_bytes_per_second = float(refill_bytes_per_second)
        self.capacity_bytes = int(capacity_bytes)
        self.borrow_bytes = int(borrow_bytes)
        self._clock = clock
        self._last_time = float(clock())
        self.balance = float(capacity_bytes if initially_full else 0)
        self.admitted_bytes = 0
        self.deferred_offers = 0
        self._lock = threading.RLock()

    def _refill_locked(self) -> None:
        now = float(self._clock())
        elapsed = max(0.0, now - self._last_time)
        self.balance = min(
            float(self.capacity_bytes),
            self.balance + elapsed * self.refill_bytes_per_second,
        )
        self._last_time = now

    def can_reserve(
        self,
        byte_count: int,
        *,
        completed_step: int,
    ) -> bool:
        del completed_step
        with self._lock:
            self._refill_locked()
            return int(byte_count) <= self.balance + float(self.borrow_bytes)

    def reserve(
        self,
        byte_count: int,
        *,
        completed_step: int,
    ) -> bool:
        del completed_step
        byte_count = int(byte_count)
        if byte_count < 0:
            raise ValueError("reserved byte count must be non-negative")
        with self._lock:
            self._refill_locked()
            if byte_count > self.balance + float(self.borrow_bytes):
                self.deferred_offers += 1
                return False
            self.balance -= float(byte_count)
            self.admitted_bytes += byte_count
            return True

    def state_dict(self) -> dict[str, float | int]:
        with self._lock:
            self._refill_locked()
            return {
                "refill_bytes_per_second": self.refill_bytes_per_second,
                "capacity_bytes": self.capacity_bytes,
                "borrow_bytes": self.borrow_bytes,
                "balance": self.balance,
                "admitted_bytes": self.admitted_bytes,
                "deferred_offers": self.deferred_offers,
            }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = (
            float(state["refill_bytes_per_second"]),
            int(state["capacity_bytes"]),
            int(state["borrow_bytes"]),
        )
        configured = (
            self.refill_bytes_per_second,
            self.capacity_bytes,
            self.borrow_bytes,
        )
        if expected != configured:
            raise ValueError("wall-clock byte-bucket configuration mismatch")
        balance = float(state["balance"])
        if balance > self.capacity_bytes or balance < -self.borrow_bytes:
            raise ValueError("invalid wall-clock byte-bucket balance")
        with self._lock:
            self.balance = balance
            self.admitted_bytes = int(state["admitted_bytes"])
            self.deferred_offers = int(state["deferred_offers"])
            # Downtime does not mint communication credit.
            self._last_time = float(self._clock())


class CompositeByteTokenBucket:
    """Atomically reserve one artifact against several independent budgets."""

    def __init__(
        self,
        *buckets: StepByteTokenBucket | WallClockByteTokenBucket,
        lock: threading.RLock | None = None,
    ) -> None:
        if not buckets:
            raise ValueError("composite byte budget requires at least one bucket")
        self.buckets = tuple(buckets)
        self._lock = lock or threading.RLock()
        self.deferred_offers = 0

    @property
    def balance(self) -> float:
        return min(float(bucket.balance) for bucket in self.buckets)

    def reserve(self, byte_count: int, *, completed_step: int) -> bool:
        with self._lock:
            if not all(
                bucket.can_reserve(
                    byte_count,
                    completed_step=completed_step,
                )
                for bucket in self.buckets
            ):
                self.deferred_offers += 1
                return False
            for bucket in self.buckets:
                if not bucket.reserve(
                    byte_count,
                    completed_step=completed_step,
                ):
                    raise RuntimeError(
                        "composite byte-budget reservation lost atomicity"
                    )
            return True


@dataclass(order=True)
class _PublishQueueItem:
    ordering: tuple[float, int, int]
    artifact: ExpertStateArtifact = field(compare=False)
    deadline_step: int = field(compare=False)
    attempts: int = field(default=0, compare=False)
    requeues: int = field(default=0, compare=False)
    fence_refusals: int = field(default=0, compare=False)
    first_fence_at: float = field(default=0.0, compare=False)
    account_bytes: int = field(default=-1, compare=False)   # r33 round 32: byte accounting cached once at enqueue
    wire_bytes: int = field(default=-1, compare=False)      # r33 round 32: wire size cached once at enqueue


# Refusal texts of the relay's ownership fences (backbone/server.py
# _state_publish_fence + _keyframe_put_fence via _evl_fence_frames /
# _accept_evl_publish): the relay decided, from the durable assignment rows,
# that THIS composer may not publish THIS key. That verdict is deterministic
# for the standing assignment, so re-offering the same frame cannot succeed.
_OWNERSHIP_FENCE_MARKERS = (
    "ownership_fenced",
    "evl_fenced",
    "not_key_holder",
    "retired_composer",
)


def _is_ownership_fence_refusal(error: object) -> bool:
    try:   # r33 round 16: a raising error representation never decides ownership
        text = repr(error)
    except Exception:  # noqa: BLE001
        return False
    return any(marker in text for marker in _OWNERSHIP_FENCE_MARKERS)


def _fence_grace_s_from_env() -> float:
    """Wall-clock seconds a fenced publication is kept alive after its FIRST
    fence refusal before the verdict is final (Review P1): retries burn in
    milliseconds, while a non-authority relay mirrors the assignment on a
    30 s cache (server._evl_resolve_assignment), so a legitimate holder's
    frame can be refused briefly right after activation."""
    import os as _os

    try:
        return max(0.0, float(_os.environ.get("MESH_STATE_PUBLISH_FENCE_GRACE_S", "45")))
    except ValueError:
        return 45.0


def _fence_requeue_cap_from_env() -> int:
    """Never-fail requeue cycles a relay-FENCED publication may burn before it
    is dropped (GPU drill D, 2026-09-12: the adopter leader re-offered its
    sibling ranks' slot keys forever -- 88 requeues by step 156 -- against a
    ``not_key_holder`` verdict that could never change). Bounded so a
    relay whose assignment mirror briefly lags still gets a second cycle."""
    import os as _os

    try:
        return max(0, int(_os.environ.get("MESH_STATE_PUBLISH_FENCE_REQUEUE_CAP", "1")))
    except ValueError:
        return 1


@dataclass(frozen=True)
class ExpertPublishCompletion:
    artifact: ExpertStateArtifact
    receipt: object
    ready_step: int
    attempts: int


def artifact_source_step(item) -> int:
    try:
        return int(item.artifact.manifest.source_step)
    except Exception:
        return int(item.deadline_step) - 8


def _item_bytes(item) -> int:
    """r33 round 32: the byte count cached at enqueue (falls back to the artifact only for items
    that predate the cache, e.g. built by hand in tests)."""
    cached = getattr(item, "account_bytes", -1)
    if cached is not None and int(cached) >= 0:
        return int(cached)
    try:
        return _queue_account_bytes(item.artifact)
    except Exception:  # noqa: BLE001
        return 0


def _item_wire_bytes_safe(item) -> int:
    """r33 round 33: wire bytes for telemetry after an ownership change -- never raises."""
    try:
        return _item_wire_bytes(item)
    except Exception:  # noqa: BLE001
        return 0


def _item_wire_bytes(item) -> int:
    """r33 round 32: the wire size cached at enqueue (artifact fallback for hand-built items)."""
    cached = getattr(item, "wire_bytes", -1)
    if cached is not None and int(cached) >= 0:
        return int(cached)
    return int(item.artifact.wire_bytes)


def _queue_account_bytes(artifact) -> int:
    """RAM the queue holds for this artifact (WS-B F3 accounting).

    Serialize-once evidence artifacts (`MESH_EVIDENCE_SERIALIZE_ONCE=1`)
    retain a built wire frame alongside their payload and expose the total
    as ``resident_bytes``; the queue's byte budget must see that, or the
    cache silently doubles the publisher's real footprint. Artifacts without
    the attribute (state artifacts, flag-off evidence) account exactly
    ``wire_bytes``, byte-identical to the historical behavior.
    """
    resident = getattr(artifact, "resident_bytes", None)
    if resident is not None:
        return int(resident)
    return int(artifact.wire_bytes)


class AsyncExpertStatePublisher:
    """Publish immutable artifacts under a hard byte budget without waiting."""

    def __init__(
        self,
        *,
        send: Callable[[ExpertStateArtifact], object],
        bucket: (
            StepByteTokenBucket
            | WallClockByteTokenBucket
            | CompositeByteTokenBucket
        ),
        max_pending: int = 4,
        max_workers: int = 1,
        max_queue_items: int = 4096,
        max_queue_bytes: int = 512 << 20,
        max_chunk_bytes: int = 64 << 20,
        max_retries: int = 3,
        never_fail_requeue_cap: int | None = None,
        report_expired: bool = False,
        fence_requeue_cap: int | None = None,
        fence_grace_s: float | None = None,
    ) -> None:
        if (
            max_pending < 1
            or max_workers < 1
            or max_queue_items < 1
            or max_queue_bytes < 1
        ):
            raise ValueError("publisher queue limits must be positive")
        if max_chunk_bytes < 1 or max_retries < 0:
            raise ValueError("publisher chunk limit must be positive")
        if never_fail_requeue_cap is not None and never_fail_requeue_cap < 1:
            raise ValueError("requeue cap must be positive or None")
        # None = requeue forever under NEVER_FAIL (authoritative state: the
        # artifact is the only copy of that version, receivers dedup, endless
        # re-offer is safe and right). A cap is for REGENERABLE payloads --
        # evidence -- where a fresh capture makes a strictly better artifact
        # and an undeliverable one must fail back to its caller so the key
        # can recapture.
        self.never_fail_requeue_cap = never_fail_requeue_cap
        # A relay ownership-fence refusal is terminal after this many
        # never-fail cycles regardless of ``never_fail_requeue_cap`` (see
        # _fence_requeue_cap_from_env): the key belongs to another composer.
        self.fence_requeue_cap = (
            _fence_requeue_cap_from_env()
            if fence_requeue_cap is None
            else max(0, int(fence_requeue_cap))
        )
        self.fence_grace_s = (
            _fence_grace_s_from_env() if fence_grace_s is None else max(0.0, float(fence_grace_s))
        )
        # Report deadline-expired queue items through poll()'s failed keys
        # instead of dropping them silently. Silent expiry left the caller's
        # pending bookkeeping (snapshots, prereduce spools/claims) live
        # forever while `_known` blocked an identical re-offer (Review
        # consolidated finding #5). Default OFF: the authoritative state
        # lane treats ANY failed key as fatal, so its expiry semantics stay
        # byte-identical.
        self.report_expired = bool(report_expired)
        self._expired_keys: list[str] = []
        self.send = send
        self.bucket = bucket
        self.max_queue_items = int(max_queue_items)
        self.max_queue_bytes = int(max_queue_bytes)
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.max_retries = int(max_retries)
        self.transport: DeferredTransport[object] = DeferredTransport(
            "expert-state-publish",
            max_pending=max_pending,
            max_workers=max_workers,
        )
        self._queue: list[_PublishQueueItem] = []
        self._queued_bytes = 0
        self._sequence = 0
        self._known: dict[str, str] = {}
        self._inflight: dict[str, _PublishQueueItem] = {}
        self._metrics: dict[str, float] = defaultdict(float)

    def enqueue(
        self,
        artifact: ExpertStateArtifact,
        *,
        priority: float,
        deadline_step: int,
    ) -> bool:
        if not math.isfinite(priority):
            raise ValueError("artifact priority must be finite")
        if deadline_step < artifact.manifest.source_step:
            raise ValueError("artifact deadline precedes its source step")
        wire_bytes = artifact.wire_bytes
        if wire_bytes > self.max_chunk_bytes:
            raise ExpertStateError(
                f"expert-state artifact exceeds chunk bound: "
                f"{wire_bytes} > {self.max_chunk_bytes}"
            )
        identity = artifact.manifest.idempotency_key
        digest = artifact.manifest.payload_sha256
        previous = self._known.get(identity)
        if previous is not None:
            if previous != digest:
                # First writer wins. Raising here killed all 8 ranks of a
                # box when a WAN retry rebuilt the same logical offer with
                # a new encode. The first digest is already the one the
                # relay / peers may have seen.
                self._metrics["identity_conflicts"] += 1.0
                return False
            self._metrics["duplicate_offers"] += 1.0
            return False
        queue_bytes = _queue_account_bytes(artifact)
        if (
            len(self._queue) >= self.max_queue_items
            or self._queued_bytes + queue_bytes > self.max_queue_bytes
        ):
            self._metrics["queue_rejected"] += 1.0
            return False
        self._known[identity] = digest
        self._sequence += 1
        heapq.heappush(
            self._queue,
            _PublishQueueItem(
                ordering=(-float(priority), int(deadline_step), self._sequence),
                artifact=artifact,
                deadline_step=int(deadline_step),
                account_bytes=int(queue_bytes),   # serialized once here, never after an ownership change
                wire_bytes=int(wire_bytes),
            ),
        )
        self._queued_bytes += queue_bytes
        self._metrics["enqueued"] += 1.0
        self._metrics["enqueued_bytes"] += float(wire_bytes)
        return True

    def discard_fenced(self, identities: Iterable[str]) -> int:
        """Forget publications superseded by an authoritative writer-term fence.

        Running RPCs cannot be recalled; receivers reject their old term. The
        transport drops their eventual completions, while admitted bytes are
        deliberately NOT refunded. Ordinary retry paths must not call this.
        """
        identities = set(identities)
        if not identities:
            return 0
        removed = [item for item in self._queue if item.artifact.manifest.idempotency_key in identities]
        if removed:
            self._queue = [item for item in self._queue if item.artifact.manifest.idempotency_key not in identities]
            heapq.heapify(self._queue)
            self._queued_bytes -= sum(_item_bytes(item) for item in removed)
        self.transport.cancel(identities)
        count = len(identities.intersection(self._known))
        for identity in identities:
            self._inflight.pop(identity, None)
            self._known.pop(identity, None)
        self._expired_keys = [identity for identity in self._expired_keys if identity not in identities]
        self._metrics["fenced_publications_discarded"] += count
        return count

    def _pop_admissible(self, completed_step: int) -> _PublishQueueItem | None:
        parked: list[_PublishQueueItem] = []
        selected = None
        while self._queue:
            candidate = heapq.heappop(self._queue)
            if completed_step > candidate.deadline_step:
                self._queued_bytes -= _item_bytes(candidate)
                self._bump("expired")   # r33 round 18: never between the pop and the terminal report
                if self.report_expired:
                    identity = candidate.artifact.manifest.idempotency_key
                    # Terminal for this offer: let the caller release its
                    # bookkeeping, and let an identical rebuild re-enqueue.
                    self._known.pop(identity, None)
                    self._expired_keys.append(identity)
                continue
            try:
                admitted = self.bucket.reserve(
                    _item_wire_bytes(candidate),
                    completed_step=completed_step,
                )
            except Exception:
                # A clock/admission error must not orphan a known artifact:
                # it has already left the heap, but no bytes were released.
                heapq.heappush(self._queue, candidate)
                for item in parked:
                    heapq.heappush(self._queue, item)
                raise
            if admitted:
                selected = candidate
                self._queued_bytes -= _item_bytes(candidate)
                break
            parked.append(candidate)
        for candidate in parked:
            heapq.heappush(self._queue, candidate)
        return selected

    def _bump(self, name: str, value: float = 1.0) -> None:
        """r33 round 17: a metric write never decides an outcome."""
        try:
            self._metrics[name] = self._metrics.get(name, 0.0) + float(value)
        except Exception:  # noqa: BLE001
            pass

    def poll(
        self,
        *,
        completed_step: int,
    ) -> tuple[tuple[ExpertPublishCompletion, ...], tuple[str, ...]]:
        completed: list[ExpertPublishCompletion] = []
        failed_keys: list[str] = []
        ready, failed = self.transport.poll(completed_step=completed_step)
        for result in ready:
            item = self._inflight.pop(result.key)
            completed.append(
                ExpertPublishCompletion(
                    artifact=item.artifact,
                    receipt=result.value,
                    ready_step=result.ready_step,
                    attempts=item.attempts + 1,
                )
            )
            self._bump("completed", 1.0)
            self._bump("completed_bytes", _item_wire_bytes_safe(item))   # r33 round 33: WIRE bytes, cached
        for key, _error in failed:
            item = self._inflight.pop(key)
            try:   # r33 round 16: one outcome's processing failure never loses its item or the others
                item.attempts += 1
                self._bump("send_failures", 1.0)
                fenced = _is_ownership_fence_refusal(_error)
                if fenced:
                    if item.fence_refusals == 0:
                        item.first_fence_at = time.monotonic()
                    item.fence_refusals += 1
                    self._bump("fence_refusals", 1.0)
                _logged = getattr(self, "_send_failure_logged", 0)
                if _logged < 24:
                    self._send_failure_logged = _logged + 1
                    try:   # r33 round 14: diagnostics never interrupt terminal processing
                        _safe_print(
                            f"[state-publish-failure {_logged + 1}/24] {key}: "
                            f"{repr(_error)[:400]}",
                            flush=True,
                        )
                    except Exception:  # noqa: BLE001
                        pass
                if item.attempts <= self.max_retries and completed_step <= item.deadline_step:
                    heapq.heappush(self._queue, item)
                    self._queued_bytes += _item_bytes(item)
                    self._bump("retries", 1.0)
                    continue
                import os as _os

                _never_fail = (
                    _os.environ.get("MESH_STATE_PUBLISH_NEVER_FAIL", "1") == "1"
                )
                _cap = self.never_fail_requeue_cap
                # A state-batch wrapper (controller _StateBatchArtifact) carries
                # many keys under one identity: one fenced member must not
                # discard its unsent siblings, so the wrapper keeps the
                # per-kind policy below (Review P1; the batch lane is opt-in).
                _is_batch = hasattr(item.artifact, "items")
                if (
                    fenced
                    and not _is_batch
                    and item.requeues >= self.fence_requeue_cap
                    and time.monotonic() - item.first_fence_at >= self.fence_grace_s
                ):
                    # The relay's ownership fence refused every attempt of this
                    # cycle: this composer is not the holder of the key (or is
                    # retired / pending-fenced). No number of identical re-offers
                    # changes the verdict; the holder rank publishes its own
                    # keys. Terminal: the caller releases its bookkeeping.
                    failed_keys.append(key)
                    self._known.pop(key, None)
                    self._bump("fenced_dropped")
                    _flogged = getattr(self, "_fence_drop_logged", 0)
                    if _flogged < 24:
                        self._fence_drop_logged = _flogged + 1
                        _safe_print(
                            "[expert-state-publish] FENCED "
                            f"{key}: the relay refused it as not this "
                            f"composer's key ({repr(_error)[:160]}); dropped "
                            f"after {item.attempts} attempts and "
                            f"{item.requeues} requeue cycle(s). Total fenced "
                            "drops this run: "
                            f"{int(self._metrics['fenced_dropped'])}.",
                            flush=True,
                        )
                    continue
                if _never_fail and (_cap is None or item.requeues < _cap):
                    # A permanently failed AUTHORITATIVE state publish used to be
                    # fatal one frame up, so one stalled peer killed this node and
                    # the dying node then killed ITS peers' publishes -- a mutual
                    # cascade from a transient stall. Receivers dedup and
                    # version-fence, so endless re-offer is safe; only the stalled
                    # peer's copy is outstanding.
                    item.requeues += 1
                    window = max(
                        1, int(item.deadline_step) - int(artifact_source_step(item))
                    )
                    item.attempts = 0
                    item.deadline_step = int(completed_step) + window
                    heapq.heappush(self._queue, item)
                    self._queued_bytes += _item_bytes(item)
                    self._bump("publish_requeues")
                    _safe_print(
                        "[expert-state-publish] retries exhausted for "
                        f"{key}; re-enqueued with fresh deadline "
                        f"{item.deadline_step} (total requeues "
                        f"{int(self._metrics['publish_requeues'])})",
                        flush=True,
                    )
                elif _never_fail:
                    # The requeue cap only exists for REGENERABLE artifacts. This
                    # one has exhausted its retries `cap` full cycles in a row:
                    # every cycle re-offered the SAME announcement, so whatever
                    # made it undeliverable (a lost provider record, an expired
                    # slot, a receiver that never fetches it) fails identically
                    # every time. Meanwhile the caller's live-upload entry pins
                    # the key as pending, which blocks the fresh capture that
                    # WOULD get through -- observed live as owned keys stuck at
                    # n=1/24 for 600 steps while base age climbed into the hard
                    # cap. Fail it back: the caller discards the snapshot, frees
                    # the key, and the next cadence publishes a fresh artifact
                    # under a fresh announcement.
                    failed_keys.append(key)
                    # Terminal: allow an identical identity to be offered again
                    # (receivers dedup downstream; retaining the entry made an
                    # identical rebuild silently vanish -- finding #5).
                    self._known.pop(key, None)
                    self._bump("undeliverable_dropped")
                    _safe_print(
                        "[expert-state-publish] dropping undeliverable "
                        f"{key} after {item.requeues} full requeue cycles; "
                        "failing back to the caller for a fresh capture. "
                        "Total dropped this run: "
                        f"{int(self._metrics['undeliverable_dropped'])}.",
                        flush=True,
                    )
                else:
                    failed_keys.append(key)
                    self._known.pop(key, None)  # terminal: see above
                    self._bump("permanent_failures", 1.0)
                    # Never-fail is off, so this artifact is genuinely gone. That
                    # is a silent quality loss unless it is stated as one.
                    _safe_print(
                        "[QUALITY-LOSS publish] permanently dropping "
                        f"{key} after {item.attempts} attempts past deadline "
                        f"{item.deadline_step}: {repr(_error)[:200]}. "
                        "Total permanent losses this run: "
                        f"{int(self._metrics['permanent_failures'])}.",
                        flush=True,
                    )


            except Exception:  # noqa: BLE001
                # r33 round 17: transactional -- re-own the item ONLY when nothing else does
                # (not already requeued, not terminally resolved); keep processing the others
                try:
                    _queued = any(q is item for q in self._queue)
                    _terminal = key not in self._known
                    if not _queued and not _terminal:
                        heapq.heappush(self._queue, item)
                        self._queued_bytes += _item_bytes(item)
                    self._bump("failure_processing_errors")
                except Exception:  # noqa: BLE001
                    pass
        while self.transport.pending_count < self.transport.max_pending:
            try:
                item = self._pop_admissible(int(completed_step))
            except Exception:  # noqa: BLE001 - the pop restored the heap; admit again next poll,
                # the completions drained above are still returned
                self._bump("admission_failures")
                break
            if item is None:
                break
            key = item.artifact.manifest.idempotency_key
            artifact = item.artifact
            _submit_error = None
            try:
                submitted = self.transport.submit(
                    key=key,
                    source_step=artifact.manifest.source_step,
                    source_epoch=artifact.manifest.membership_epoch,
                    deadline_step=item.deadline_step,
                    payload_bytes=_item_wire_bytes(item),
                    fn=lambda artifact=artifact: self.send(artifact),
                    metadata={
                        "layer_index": artifact.manifest.key.layer_index,
                        "expert_id": artifact.manifest.key.expert_id,
                        "base_version": artifact.manifest.base_version,
                        "new_version": artifact.manifest.new_version,
                    },
                )
            except Exception as _submit_exc:  # noqa: BLE001 - kept in a name that survives the block
                submitted = False
                # a frame-free record: the exception itself would cycle
                # through this frame (b129 OOM RCA retention class)
                _submit_error = install_error_record(_submit_exc)
            if not submitted:
                # r33 round 13/14: ownership goes back to the queue FIRST (bytes re-accounted);
                # diagnostics after; a refused or raising submit is retried next poll
                self._queued_bytes += _item_bytes(item)
                heapq.heappush(self._queue, item)
                try:
                    self._bump("submit_refused")
                    if _submit_error is not None:
                        self._bump("submit_failures")
                        _safe_print(f"[expert-state publisher] submit failed for {key}: {_submit_error!r}; requeued", flush=True)
                except Exception:  # noqa: BLE001
                    pass
                break
            self._inflight[key] = item
            self._bump("submitted", 1.0)
        if self._expired_keys:
            # Deadline expiry discovered while admitting this poll's sends:
            # surfaced as terminal failures so callers release bookkeeping
            # (finding #5). Only populated with report_expired=True.
            failed_keys.extend(self._expired_keys)
            self._expired_keys.clear()
        try:
            return tuple(completed), tuple(failed_keys)
        except MemoryError:   # r33 round 32: the outcomes are already collected -- hand the lists over
            return completed, failed_keys

    @property
    def queue_depth(self) -> int:
        """Undelivered QUEUE ITEMS (queued + in flight), containers count 1."""
        return len(self._queue) + len(self._inflight)

    @property
    def backlog_artifacts(self) -> int:
        """Undelivered ARTIFACTS: batch containers count every member.

        Age-pause admission must see real artifact backlog -- a batch
        wrapper collapsing N rows into one queue item made the publisher
        look idle under combined flags (Review consolidated finding #18).
        """
        total = 0
        for item in self._queue:
            members = getattr(
                getattr(item, "artifact", None), "artifacts", None
            )
            total += len(members) if members is not None else 1
        for item in self._inflight.values():
            members = getattr(
                getattr(item, "artifact", None), "artifacts", None
            )
            total += len(members) if members is not None else 1
        return total

    def metrics(self) -> dict[str, float]:
        values = dict(self._metrics)
        values.update(
            {
                "queue_items": float(len(self._queue)),
                "queue_bytes": float(self._queued_bytes),
                "inflight": float(len(self._inflight)),
                "token_balance_bytes": float(self.bucket.balance),
                "token_debt_bytes": max(0.0, -float(self.bucket.balance)),
            }
        )
        values.update(
            {
                f"transport_{name}": value
                for name, value in self.transport.metrics().items()
            }
        )
        return values

    def close(self) -> None:
        self.transport.close(drain=False)


class PreparedExpertState:
    """OWNER handle of one prepared state's device values (b129 OOM RCA).

    The receiver's prepare semaphore counts live handles, and a handle
    releases its slot ONLY in ``release()``, at the moment it drops its value
    -- exactly once, idempotently. Locals and lists hold handles, so a
    lingering reference can never keep the tensors of a released state
    alive. Reading ``value`` after ``release()`` raises.
    """

    __slots__ = ("artifact", "_value", "_on_release", "_released", "_batch_pin", "__weakref__")

    def __init__(self, artifact: ExpertStateArtifact, value: object, *, on_release=None) -> None:
        self.artifact = artifact
        self._value = value
        self._on_release = on_release
        self._released = False
        self._batch_pin = None

    @property
    def value(self) -> object:
        if self._released:
            raise RuntimeError(
                "prepared expert state used after release: "
                f"{getattr(getattr(self.artifact, 'manifest', None), 'idempotency_key', '?')}"
            )
        return self._value

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._value = None
        callback, self._on_release = self._on_release, None
        if callback is not None:
            callback(self)

    def __repr__(self) -> str:
        return (
            f"PreparedExpertState({getattr(getattr(self.artifact, 'manifest', None), 'idempotency_key', '?')}"
            f"{', released' if self._released else ''})"
        )


class _HandleDict(dict):
    """One key's ready versions. Removing a handle RELEASES it (discard),
    except ``take`` -- the ownership transfer to an apply list, whose owner
    releases it after the install."""

    @staticmethod
    def _release(value) -> None:
        release = getattr(value, "release", None)
        if release is not None:
            release()

    def take(self, version):
        return dict.pop(self, version)

    def pop(self, version, *default):
        if version not in self:
            if default:
                return default[0]
            raise KeyError(version)
        value = dict.pop(self, version)
        self._release(value)
        return value

    def popitem(self):
        item = dict.popitem(self)
        self._release(item[1])
        return item

    def __delitem__(self, version) -> None:
        value = self[version]
        dict.__delitem__(self, version)
        self._release(value)

    def __setitem__(self, version, value) -> None:
        old = dict.get(self, version)
        dict.__setitem__(self, version, value)
        if old is not None and old is not value:
            self._release(old)

    def clear(self) -> None:
        values = list(dict.values(self))
        dict.clear(self)
        for value in values:
            self._release(value)


class AsyncExpertStateReceiver:
    """Prepare state in a background queue and apply only at safe boundaries."""

    def __init__(
        self,
        *,
        active_versions: Mapping[ExpertStateKey, int],
        active_checksums: Mapping[ExpertStateKey, str],
        prepare: Callable[[ExpertStateArtifact], object],
        prepare_many: object | None = None,
        apply: Callable[[PreparedExpertState], None],
        apply_many: object | None = None,
        is_ready: Callable[[object], bool] | None = None,
        max_pending: int = 4,
        max_apply_per_poll: int = 64,
    ) -> None:
        if set(active_versions) != set(active_checksums):
            raise ValueError("receiver version and checksum rosters must match")
        if max_pending < 1 or max_apply_per_poll < 1:
            raise ValueError("receiver queue limits must be positive")
        self.active_versions = {key: int(value) for key, value in active_versions.items()}
        self.active_checksums = {
            key: str(value) for key, value in active_checksums.items()
        }
        self.prepare = prepare
        self.prepare_many = prepare_many
        self.apply = apply
        self.apply_many = apply_many
        self.is_ready = is_ready or (lambda _value: True)
        # start023 row 94: keys THIS composer owns activate ahead of remote
        # deliveries. The first fleet-wide fold wave queued ~230 artifacts per
        # receiver; an owner's own fold artifact waited behind lower-sorted keys
        # for > 32 steps and the deferred-mint detector reset a healthy key.
        self.priority_keys: set[ExpertStateKey] = set()
        import os as _os

        # Demand at C=8 is ~70 receiver activations/step; the old fixed 64
        # under-served the schedule once prepare stopped being the gate.
        self.max_apply_per_poll = int(
            _os.environ.get(
                "MESH_STATE_MAX_APPLY_PER_POLL", str(max(128, max_apply_per_poll))
            )
        )
        import os as _os_w
        from concurrent.futures import ThreadPoolExecutor as _TPE_w

        _prep_workers = max(
            1, int(_os_w.environ.get("MESH_STATE_PREPARE_WORKERS", "1"))
        )
        # Prepare capacity must exceed the ~77/step arrival rate at C=24;
        # one worker measured just under it, so receive queues build ~25/step
        # (1200 deep on the px-outer coordinator node, 600 on its peers) and
        # each queued state is one version of consumer staleness. Artifacts
        # are independent and the heavy stages release the GIL; the cohort
        # merge fences each source event, so multi-worker prepare is safe.
        self.transport: DeferredTransport[object] = DeferredTransport(
            "expert-state-prepare",
            max_pending=max_pending,
            executor=(
                _mesh_threads.ThreadPoolExecutor(
                    max_workers=_prep_workers,
                    thread_name_prefix="mesh-expert-state-prepare",
                )
                if _prep_workers > 1
                else None
            ),
        )
        self._queued: deque[ExpertStateArtifact] = deque()
        # r33 round 29/30: recovery containers preallocated (no first-use allocation on a recovery
        # path); the submission snapshot and its scratch sets persist across calls so a failed
        # restoration is a retained obligation retried by the next submission pass
        self._failed_result_retry: dict = {}
        self._failed_cleanup_retry: list = []
        # r33 round 33: a failed-apply rollback is a retained obligation (log, start index, error)
        # until it completes; the known-map sweep uses a preallocated scratch list
        self._rollback_obligations: list = []   # r33 round 34: every retained rollback, in order
        self._known_sweep_scratch: list = []
        self._submit_snapshot: list = []
        self._submit_extra: list = []
        self._submit_scratch_ids: set = set()
        self._submit_restore_pending: bool = False
        self._inflight: dict[str, ExpertStateArtifact] = {}
        self._ready: dict[ExpertStateKey, dict[int, PreparedExpertState]] = defaultdict(_HandleDict)
        # b129 OOM RCA: prepare semaphore slots held by LIVE handles (a
        # coalesced batch holds its full size until its last member releases)
        self._slots_in_use = 0
        self._live_handles = 0
        self._slot_lock = threading.Lock()
        self._tail_versions = dict(self.active_versions)
        self._tail_checksums = dict(self.active_checksums)
        self._last_completed_step = 0
        # Local enqueue step per queued artifact identity (r5 repair storm):
        # held-patch ageing runs on THIS consumer's clock from the step the
        # patch was first queued here -- never against the owner's
        # manifest.source_step, which is another box's clock.
        self._queued_at: dict[str, int] = {}
        # start023 rows 104-106 (2026-09-10): activation runs on THIS
        # receiver's clock. `activation_step` in a manifest is the SENDER's
        # step plus its delay; comparing it against the receiver's own step
        # made every box that was behind install everyone's folds late by
        # exactly its step deficit (a 1,000-step spread = a 1,000-step
        # queue), starved the owner's own fold artifact behind thousands of
        # un-activatable foreign ones, and fed the deferred-mint reset loop.
        # An artifact is due `delay` of the receiver's OWN steps after it
        # was staged here; `delay` is the sender's intended delay
        # (activation_step - source_step), bounded.
        self._arrival_step: dict[str, int] = {}
        # Receiver training step at which each artifact was ENQUEUED here
        # (age/starvation metrics). Distinct from `_arrival_step`, which for
        # this composer's own artifacts is their DECLARED source step so they
        # activate exactly at their declared activation step (a repair
        # keyframe declares source 0: its age must not read as "3,800 steps").
        self._enqueue_step: dict[str, int] = {}
        self._has_polled = False
        # The TRAINING step this receiver is at (arrivals are stamped with it).
        # A checkpoint drain polls at a lookahead watermark (completed +
        # activation_delay + 2) and must pass the real step as
        # ``training_step``; otherwise artifacts arriving during the drain
        # would inherit the watermark and never become due inside it.
        self._last_training_step = 0
        # One priority-prepare allowance per poll (poll submits twice).
        self._priority_left = 0
        self._known: dict[str, str] = {}
        self._repair_required: set[ExpertStateKey] = set()
        self._invalidated_ids: set[str] = set()
        # EVL §3.4: cached active-state root; None = recompute on next root().
        self._root_cache: str | None = None
        # Monotonic receiver revision (Review EVL-client r3 #3): bumped on
        # every stage / invalidation / commit / rollback / debt clear so a
        # sync response can be CAS'd against the exact state its request
        # was built from (root equality alone permits ABA).
        self._revision = 0
        # Poison FLOOR (Review 51f2 r2 #1, r3 #1): the highest version at
        # which this receiver refused a same-version content conflict (or an
        # identity equivocation). Every later non-patch root at or below it
        # refuses -- a third checksum at that version, the invalidated
        # legitimate root, a formerly below-tail frame after a later tail
        # reset -- until a STRICTLY higher root activates. `_known` is
        # written only on acceptance, so without a floor a refused frame
        # redelivered after the tail reset would sit above the reset tail
        # and install. One int per key: no unbounded growth.
        self._poison_floor: dict[ExpertStateKey, int] = {}
        # Held writer term per key (active row / staged tail; 0 = identity
        # era). A keyframe at the held version with DIFFERENT bytes and a
        # strictly HIGHER term is a lineage reset (promotion/handoff), not
        # the fork class: accepted as a re-root (start022, 2026-09-09).
        self.active_terms: dict[ExpertStateKey, int] = {key: 0 for key in self.active_versions}
        self._tail_terms: dict[ExpertStateKey, int] = dict(self.active_terms)
        # Held lineage epoch per key (owner lineage resets, 2026-09-09).
        self.active_lineage: dict[ExpertStateKey, int] = {key: 0 for key in self.active_versions}
        self._tail_lineage: dict[ExpertStateKey, int] = dict(self.active_lineage)
        # Operator resync (runtime_controls expert_repair.resync): keys whose
        # held row is reported as unknown (version -1) to the relay so the
        # absolute head is served, and whose next keyframe is accepted at
        # any version >= active whatever its checksum.
        self._reroot_pending: set[ExpertStateKey] = set()
        # Keys whose armed resync resolved as "already equal" (nothing to
        # install): the trainer's stale sweep drains these as fresh
        # activations, or it re-requests the same version forever.
        self._reroot_equal_keys: set[ExpertStateKey] = set()
        # The ONE artifact identity per key that stage() accepted as a
        # re-root; the bridge's prepare/commit same-version fences admit
        # exactly it (reroot_identity_matches). Cleared at activation.
        self._reroot_identity: dict[ExpertStateKey, str] = {}
        # start023 row 101: the identity of the LAST activated re-root per key.
        # Under MESH_STATE_RECV_SPLIT the activation bookkeeping (which pops
        # _reroot_identity) runs before the deferred commit, and the commit's
        # same-version check asks reroot_check() -- it must still say yes.
        self._reroot_activated_identity: dict[ExpertStateKey, str] = {}
        # Keys whose accepted re-root was FORCED (operator resync / restore):
        # if that root never lands the resync is re-armed (Review round-13).
        self._reroot_forced: set[ExpertStateKey] = set()
        # Effective authority learned for the accepted staged re-root (its
        # own stamps, raised by a content-identical stamped sibling); the
        # activation commits exactly this (Review round-14 P1).
        self._reroot_authority: dict[ExpertStateKey, tuple[int, int]] = {}
        # start023 row 80 forensics: the identity of the artifact whose bytes are
        # ACTIVE per key, so a same-version conflict names both producers.
        self.active_identities: dict[ExpertStateKey, str] = {}
        self._metrics: dict[str, float] = defaultdict(float)
        # b129 OOM RCA: cohort-install failures are exported from the first
        # poll (a leak/ratchet source must be visible before it kills a box).
        for _cohort_metric in (
            "failed_cohorts",
            "failed_cohort_members",
            "post_commit_bookkeeping_errors",
        ):
            self._metrics[_cohort_metric] = 0.0
        self._recent_errors: deque[tuple[str, str]] = deque(maxlen=32)
        self._lock = threading.RLock()
        # WS-B F7 (MESH_STATE_RECV_SPLIT=1): poll() snapshots the apply list
        # under the lock and runs the GPU applies OUTSIDE it, so the
        # backbone poller's stage() never waits behind a poll's worth of
        # commit_code_install launches. Version/checksum bookkeeping still
        # advances under the lock, and _submit_queued only ever runs inside
        # poll(), strictly after the applies land -- so a prepare can never
        # race an install it depends on. Default OFF: applies stay in-lock.
        self._recv_split = (
            _os.environ.get("MESH_STATE_RECV_SPLIT", "0") == "1"
        )
        # Applies selected but not yet landed (split mode only). Surfaced
        # through metrics() so quiescence checks cannot observe "all queues
        # empty" while an apply is still mutating authoritative state.
        self._applying = 0

    def _poison_version(self, key: ExpertStateKey, version: int) -> None:
        """Raise the per-key poison floor to ``version`` (monotone)."""
        if int(version) > self._poison_floor.get(key, -1):
            self._poison_floor[key] = int(version)

    def _invalidate_patch_tail(self, key: ExpertStateKey) -> None:
        retained: deque[ExpertStateArtifact] = deque()
        while self._queued:
            artifact = self._queued.popleft()
            if artifact.manifest.key == key:
                ident = artifact.manifest.idempotency_key
                getattr(self, "_queued_at", {}).pop(ident, None)
                self._forget_arrival(ident, None)
                # Review EVL-client r6 #1: a relay artifact that is merely
                # QUEUED/READY has no completion to fence -- it is dropped
                # right here -- so a tombstone would only leak until the
                # exact id returns. Legacy ids keep the pinned semantics.
                if ":evl-" not in ident:
                    self._invalidated_ids.add(ident)
                self._metrics["invalidated_descendants"] += 1.0
            else:
                retained.append(artifact)
        self._queued = retained

        ready = self._ready.pop(key, {})
        for prepared in ready.values():
            ident = prepared.artifact.manifest.idempotency_key
            self._forget_arrival(ident, None)
            if ":evl-" not in ident:
                self._invalidated_ids.add(ident)
            self._metrics["invalidated_descendants"] += 1.0
        prepared = None
        ready.clear()   # discarded: every handle releases its values + slot

        for identity, artifact in self._inflight.items():
            members = artifact if isinstance(artifact, tuple) else (artifact,)
            for member in members:
                if member.manifest.key == key:
                    # Mark the MEMBER identity: the ready path checks each
                    # coalesced member individually.
                    self._invalidated_ids.add(member.manifest.idempotency_key)
                    self._metrics["invalidated_descendants"] += 1.0

        _staged_root = self._reroot_identity.pop(key, None)
        if _staged_root is not None:
            # Review round-13 P1: the accepted re-root never landed. A FORCED
            # root (operator resync / restore) is re-armed so the next sync
            # asks for the head again and the exact identity may return; a
            # lineage/term root is re-served by the relay through the
            # repair debt below.
            self._known.pop(_staged_root, None)
            self._reroot_authority.pop(key, None)
            if key in self._reroot_forced:
                self._reroot_forced.discard(key)
                self._reroot_pending.add(key)
                self._metrics["reroot_rearmed"] += 1.0
            self._metrics["staged_reroot_dropped"] += 1.0
        self._repair_required.add(key)
        self._tail_versions[key] = self.active_versions[key]
        self._tail_checksums[key] = self.active_checksums[key]
        self._tail_terms[key] = self.active_terms.get(key, 0)
        self._tail_lineage[key] = self.active_lineage.get(key, 0)
        self._revision += 1
        # Review EVL-client r2 #1 / r3 #2: an invalidated OR FAILED relay
        # consolidation's identity must not stay "known" -- the relay
        # re-serves the SAME cached consolidation (same update_id
        # "evl-cons-*") and a permanent duplicate verdict would wedge the
        # key. A failed prepare/apply never enters _invalidated_ids, so
        # sweep _known for this key's consolidations directly.
        # identity must not stay "known" -- the relay re-serves the SAME
        # cached consolidation (same update_id "evl-cons-*") after the chain
        # breaks, and a permanent duplicate verdict would wedge the key.
        # Legacy identities keep the pinned semantics (an invalidated owner
        # root stays a duplicate; only a strictly higher root re-roots,
        # tests/test_keyframe_version_bump.py); fenced completions still
        # refuse stale prepared results through _invalidated_ids.
        needle = f":{key.wire_key}:"
        # r33 round 33: no known-map-sized allocation on a rollback/repair path (preallocated scratch)
        _scratch = getattr(self, "_known_sweep_scratch", None)
        if _scratch is None:
            _scratch = self._known_sweep_scratch = []
        _scratch.clear()
        for identity in self._known:
            # consolidations ("evl-cons-*") AND relay snapshots ("evl-snap-*",
            # Review r4 #2): both are cached relay artifacts re-served verbatim.
            if ":evl-" in identity and needle in identity:
                _scratch.append(identity)
        for identity in _scratch:
            self._known.pop(identity, None)
        _scratch.clear()

    def root(self) -> str:
        """EVL §3.4 digest of this receiver's CHAIN HEAD: (wire_key ->
        tail version, tail checksum). The tail is what a consolidated patch
        must chain from (staged-but-not-yet-applied installs included);
        using the active bank instead let a patch based on the active
        version land while a staged successor was pending and invalidate a
        healthy tail (Review EVL-client r2 #3). Uses the shared
        ``active_state_root`` so a relay's root over the same tuples is
        byte-comparable. Recomputed on demand (cheap: 4k blake2b)."""
        with self._lock:
            root = active_state_root(
                (
                    key.wire_key,
                    -1 if key in self._reroot_pending else int(self._tail_versions[key]),
                    "" if key in self._reroot_pending else str(self._tail_checksums[key]),
                )
                for key in self._tail_versions
            )
            self._root_cache = root
            return root

    def root_and_snapshot(self) -> tuple[str, list[tuple[str, int, str]]]:
        """Root and have-vector from ONE lock acquisition, so the pair a
        SyncExperts request carries is self-consistent (Review r1 #10)."""
        with self._lock:
            return self.root(), self.active_snapshot()

    def sync_view(self) -> tuple[str, list[tuple[str, int, str]], int]:
        """(root, have-vector, revision) from ONE lock acquisition -- the
        exact receiver state a SyncExperts request is built from."""
        with self._lock:
            return self.root(), self.active_snapshot(), int(self._revision)

    def revision(self) -> int:
        with self._lock:
            return int(self._revision)

    def holds_at_least(self, key: ExpertStateKey, version: int, checksum: str) -> bool:
        """Whether the staged chain for ``key`` is already at or past
        ``version`` (exactly ``(version, checksum)`` when at it): the
        outcome of a link the client is about to give up on is held, so
        the rest of that link's chain may still be offered (r38 Review #2).
        Repair debt / an armed resync hold nothing usable."""
        with self._lock:
            if key not in self._tail_versions:
                return False
            if key in self._repair_required or key in self._reroot_pending:
                return False
            tail = int(self._tail_versions[key])
            if tail > int(version):
                return True
            return tail == int(version) and str(self._tail_checksums[key]) == str(checksum)

    def _wire_index_locked(self) -> dict[str, ExpertStateKey]:
        """wire_key -> key over the roster; rebuilt when the roster grows
        (promotion). Caller holds ``_lock``."""
        index = getattr(self, "_wire_index", None)
        if index is None or len(index) != len(self._tail_versions):
            index = {key.wire_key: key for key in self._tail_versions}
            self._wire_index = index
        return index

    def chain_signatures(
        self, wire_keys
    ) -> dict[str, tuple[int, str, bool, bool, int]]:
        """Per-key chain signature: (tail version, tail checksum, in repair
        debt, re-root pending, receiver mutation revision). A served item that this receiver refused
        with intake open is refused again for as long as the key's signature
        is unchanged, so the client can skip re-fetching it (baseskew
        2026-09-20: refused/duplicate items were re-served every sync);
        any change (a chain advance, an invalidation that popped the
        relay identities, an armed resync) re-admits it."""
        with self._lock:
            index = self._wire_index_locked()
            out: dict[str, tuple[int, str, bool, bool, int]] = {}
            for wire_key in wire_keys:
                key = index.get(str(wire_key))
                if key is None:
                    continue
                out[str(wire_key)] = (
                    int(self._tail_versions[key]),
                    str(self._tail_checksums[key]),
                    key in self._repair_required,
                    key in self._reroot_pending,
                    int(self._revision),
                )
            return out

    def debt_wire_keys(self) -> list[str]:
        """wire_keys whose patch chain is broken here (repair debt)."""
        with self._lock:
            return [key.wire_key for key in self._repair_required]

    def reroot_wire_keys(self) -> list[str]:
        """Keys explicitly awaiting an absolute, including those without debt."""
        with self._lock:
            return [key.wire_key for key in self._reroot_pending]

    def clear_repair_debt(
        self, expected_root: str = "", expected_revision: int | None = None
    ) -> int:
        """EVL §3.4: when the relay confirms chain head == latest for every
        key (root match), repair debt is stale -- clear it so the next patch
        chains from the head. CAS on the receiver REVISION (Review r2 #3 /
        r3 #3: root equality alone permits ABA); the root is a secondary
        check. Poisoned keys keep their debt (r3 #4): only a strictly higher
        root may re-root them. Returns the number cleared."""
        with self._lock:
            if expected_revision is not None and int(expected_revision) != int(self._revision):
                self._metrics["repair_debt_clear_skipped_stale"] += 1.0
                return 0
            if expected_root and self.root() != expected_root:
                self._metrics["repair_debt_clear_skipped_stale"] += 1.0
                return 0
            cleared = 0
            for key in list(self._repair_required):
                if self._poison_floor.get(key, -1) >= int(self._tail_versions[key]):
                    self._metrics["repair_debt_kept_poisoned"] += 1.0
                    continue
                self._repair_required.discard(key)
                cleared += 1
            if cleared:
                self._revision += 1
            self._metrics["repair_debt_cleared"] += float(cleared)
            return cleared

    def active_snapshot(self) -> list[tuple[str, int, str]]:
        """EVL §3.4 have-vector: (wire_key, version, checksum) for every
        active key, taken under the receiver lock."""
        with self._lock:
            return [
                (
                    key.wire_key,
                    -1 if key in self._reroot_pending else int(self._tail_versions[key]),
                    "" if key in self._reroot_pending else str(self._tail_checksums[key]),
                )
                for key in self._tail_versions
            ]

    def stage(self, artifact: ExpertStateArtifact) -> bool:
        with self._lock:
            manifest = artifact.manifest
            key = manifest.key
            if key not in self.active_versions:
                raise ExpertStateError(f"artifact targets unknown expert {key.wire_key}")
            identity = manifest.idempotency_key
            previous = self._known.get(identity)
            if previous is not None:
                if previous != manifest.payload_sha256:
                    # Identity equivocation: one idempotency key, two
                    # payloads. Whichever arrived first won on THIS
                    # receiver; another receiver may hold the other bytes
                    # at the same version. Same class as a same-version
                    # content conflict (Review 51f2 r3 #1): poison the
                    # version and take repair debt so only a strictly
                    # higher root re-roots the key.
                    self._metrics["identity_conflicts"] += 1.0
                    self._poison_version(key, int(manifest.new_version))
                    self._invalidate_patch_tail(key)
                    return False
                if key not in self._reroot_pending or manifest.kind != "keyframe":
                    self._metrics["duplicate_artifacts"] += 1.0
                    return False
                # Review round-14 P1: an armed operator resync may be answered
                # with a head this receiver already knows (the relay serves
                # the owner's original absolute): same bytes, so not an
                # equivocation -- fall through to the forced path, which
                # either proves equality or re-roots.
                self._metrics["duplicates_revisited_for_resync"] += 1.0
            if manifest.kind == "patch":
                if int(manifest.new_version) <= self._poison_floor.get(key, -1):
                    # r3 #4: a patch is a root too -- nothing at or below a
                    # poisoned version may land, chained or not.
                    self._metrics["poisoned_redeliveries"] += 1.0
                    return False
                if self._superseded(key, manifest, identity):
                    # Review round-13 P1: a patch chained under an authority
                    # BELOW the held one (an old-lineage fold arriving after
                    # the producer's reset, or behind a staged re-root) is a
                    # zombie even when its base bytes match; the relay
                    # refuses the same patch. Nothing is invalidated.
                    self._metrics["superseded_authority_patches"] += 1.0
                    return False
                _tail_v = int(self._tail_versions[key])
                if int(manifest.new_version) < _tail_v or (
                    int(manifest.new_version) == _tail_v
                    and str(manifest.new_checksum) == str(self._tail_checksums[key])
                ):
                    # r38 (Review #2): the chain already reached this link's
                    # outcome (a concurrent lane staged the same version, or
                    # a later one) before this offer arrived. The offer is
                    # STALE, not a chain break: refuse it without touching
                    # a healthy tail. A same-version DIFFERENT-content patch
                    # keeps falling through to the conflict fences below.
                    self._metrics["stale_patch_behind_tail"] = (
                        self._metrics.get("stale_patch_behind_tail", 0.0) + 1.0
                    )
                    return False
                is_consolidation = str(manifest.update_id).startswith("evl-cons-")
                if is_consolidation and (
                    int(manifest.base_version) != int(self._tail_versions[key])
                    or str(manifest.base_checksum) != str(self._tail_checksums[key])
                ):
                    # r3 #3: a consolidation is relative to the snapshot the
                    # request carried; a base mismatch means THAT snapshot
                    # went stale (the head moved meanwhile), not that this
                    # chain broke. Refuse without invalidating a healthy
                    # tail; the next sync asks from the new head.
                    self._metrics["stale_consolidation_refused"] += 1.0
                    return False
                if key in self._repair_required:
                    # EVL §3.1: a relay-consolidated patch starts EXACTLY at
                    # this receiver's active state (base == tail after the
                    # tail invalidation, checksum-bound). That is a legitimate
                    # chain re-root -- as good as a keyframe, at a fraction of
                    # the bytes -- so admit it and retire the debt (Review
                    # EVL-client r1 #9). Any other patch stays refused.
                    # Only RELAY-CONSOLIDATED patches (update_id "evl-cons-*",
                    # EXPERT_VERSION_LOG.md §3.1) may re-root: an owner patch
                    # never legitimately restarts at an old base, and the
                    # pinned invariant "debt refuses patches until a keyframe"
                    # stays intact for the legacy lane.
                    if (
                        str(manifest.update_id).startswith("evl-cons-")
                        and int(manifest.base_version) == int(self._tail_versions[key])
                        and str(manifest.base_checksum) == str(self._tail_checksums[key])
                        # r2 #2: never re-root at or below a poisoned version.
                        and int(manifest.new_version) > self._poison_floor.get(key, -1)
                    ):
                        self._repair_required.discard(key)
                        # r3 #2: a re-offered consolidation may still carry a
                        # tombstone from its earlier invalidation; the
                        # completion fence must admit THIS staging.
                        self._invalidated_ids.discard(identity)
                        self._metrics["repair_rerooted_by_patch"] += 1.0
                    else:
                        self._metrics["repair_required"] += 1.0
                        return False
                if (
                    manifest.base_version != self._tail_versions[key]
                    or manifest.base_checksum != self._tail_checksums[key]
                ):
                    self._invalidate_patch_tail(key)
                    self._metrics["repair_required"] += 1.0
                    return False
            elif manifest.new_version < self.active_versions[key] or (
                manifest.new_version == self.active_versions[key]
                and manifest.new_checksum == self.active_checksums[key]
            ):
                # Behind, or an exact duplicate of the active state.
                if manifest.new_version == self.active_versions[key]:
                    forced_equal = key in self._reroot_pending
                    if forced_equal:
                        # Operator resync against a head we already hold:
                        # proof of equality is the repair.
                        self._reroot_pending.discard(key)
                        self._repair_required.discard(key)
                        self._poison_floor.pop(key, None)
                        self._root_cache = None
                        self._revision += 1
                        self._metrics["reroot_already_equal"] += 1.0
                        self._reroot_equal_keys.add(key)
                    _active_auth = (int(self.active_terms.get(key, 0)), int(self.active_lineage.get(key, 0)))
                    _offered = self._offered_authority(manifest)
                    _known = self._lineage_known(manifest, identity)
                    if not _known:
                        # unknown lineage: keep ours under the same term
                        _offered = (_offered[0], _active_auth[1] if _offered[0] == _active_auth[0] else 0)
                    if _offered > _active_auth:
                        # Same bytes under a newer authority: adopt it in
                        # place (nothing to install). The staged tail keeps
                        # its own authority if that is higher (a same
                        # version re-root can be staged at the active
                        # version; version equality says nothing about it).
                        if _offered[0] > _active_auth[0]:
                            self._metrics["term_advanced_in_place"] += 1.0
                        else:
                            self._metrics["lineage_advanced_in_place"] += 1.0
                        self.active_terms[key], self.active_lineage[key] = _offered
                        _tail_auth = (int(self._tail_terms.get(key, 0)), int(self._tail_lineage.get(key, 0)))
                        if _offered > _tail_auth:
                            if (
                                int(self._tail_versions.get(key, self.active_versions[key])) != int(self.active_versions[key])
                                or key in self._reroot_identity
                                or bool(self._ready.get(key))
                            ):
                                # Review round-13: the active bytes were just
                                # confirmed under a HIGHER authority than the
                                # staged tail's -- a queued lower-authority
                                # re-root (or patches chained under the old
                                # lineage) is a zombie now and must not
                                # install over them. Drop the tail; the bytes
                                # are right, so no repair debt.
                                self._invalidate_patch_tail(key)
                                self._repair_required.discard(key)
                                self._reroot_identity.pop(key, None)
                                self._reroot_pending.discard(key)
                                self._reroot_forced.discard(key)
                                self._metrics["staged_tail_superseded_in_place"] += 1.0
                            self._tail_terms[key], self._tail_lineage[key] = _offered
                    if forced_equal and _offered >= _active_auth:
                        # An absolute that proves forced-resync equality is
                        # a benign duplicate. Retain that verdict so the node
                        # worker can share it even if force_reroot evicted its
                        # old relay identity. Lower-authority frames stay out.
                        self._known[identity] = manifest.payload_sha256
                self._metrics["stale_keyframes"] += 1.0
                return False
            elif (
                key in self._reroot_identity
                and manifest.new_version == self._tail_versions[key]
                and manifest.new_checksum == self._tail_checksums[key]
            ):
                # Review round-13 P1: a content-identical sibling of the
                # accepted staged re-root (the owner's absolute vs the
                # relay's re-encoding of it, other identity) duplicates what
                # is already staged -- not a conflict with the ACTIVE row,
                # even at the active version. The accepted identity stays;
                # a strictly higher KNOWN authority on the sibling is
                # adopted for the tail.
                if self._lineage_known(manifest, identity):
                    _offered = self._offered_authority(manifest)
                    _tail_auth = (int(self._tail_terms.get(key, 0)), int(self._tail_lineage.get(key, 0)))
                    if _offered > _tail_auth:
                        self._tail_terms[key], self._tail_lineage[key] = _offered
                    _learned = self._reroot_authority.get(key)
                    if _learned is None or _offered > _learned:
                        self._reroot_authority[key] = _offered
                self._metrics["staged_root_sibling_duplicates"] += 1.0
                return False
            elif self._reroot_allowed(key, manifest):
                # Lineage reset: an operator resync for this key, or a
                # keyframe whose writer term is strictly above the held
                # one (terms advance only through assignment CAS). The
                # held row/tail is discarded and this root re-roots the
                # key at whatever version it carries (>= active).
                self._accept_reroot(key, manifest, identity)
            elif manifest.kind == "keyframe" and self._superseded(key, manifest, identity):
                # SUPERSEDED AUTHORITY (Review round-10 P1): a keyframe from a
                # lineage epoch or writer term strictly below what this
                # receiver already holds or has staged is an older root
                # arriving late (out-of-order delivery). Refuse it quietly:
                # it must never reach the same-version conflict path, which
                # would poison the version and invalidate the ACCEPTED root.
                self._metrics["superseded_authority_keyframes"] += 1.0
                return False
            elif int(manifest.new_version) <= self._poison_floor.get(key, -1):
                # At or below the poison floor (Review 51f2 r3 #1): this
                # receiver refused a conflict at (or above) this version, so
                # nothing at that number is trustworthy any more -- a third
                # checksum, the invalidated legitimate root, a formerly
                # below-tail frame after a later tail reset -- whatever the
                # tail says now. Only a strictly higher root re-roots the
                # key. (An exact duplicate of the ACTIVE state stays the
                # silent stale drop above: it installs nothing either way.)
                self._metrics["same_version_content_conflicts"] += 1.0
                self._metrics["poisoned_redeliveries"] += 1.0
                return False
            elif manifest.new_version < self._tail_versions[key]:
                # Behind the STAGED tail (Review 51f2 review #1): an owner
                # mints repairs strictly above everything it has published,
                # so a keyframe below what this receiver already accepted is
                # a late re-delivery, never a newer root. Admitting it would
                # rewind the tail under queued descendants. Silent, counted.
                self._metrics["stale_keyframes"] += 1.0
                self._metrics["below_tail_keyframes"] += 1.0
                return False
            elif manifest.new_version == self.active_versions[key] or (
                manifest.new_version == self._tail_versions[key]
                and manifest.new_checksum != self._tail_checksums[key]
            ):
                # FAIL CLOSED (51f2 fork postmortem, 2026-09-03): a keyframe
                # claiming a version this receiver already holds (active) or
                # has already staged (tail) with DIFFERENT bytes. The old rule
                # installed it as an "equal-version repair root"; because
                # delivery is not universal, receivers of the frame took the
                # new bytes and the rest kept the old ones -- two replica
                # groups at one (base, scale), which the owner then "repaired"
                # with yet another same-version frame (3,505/4,096 keys forked
                # at the step-1600 commit). Owners now mint repairs at a NEW
                # version (encode_keyframe), so a same-version conflict is
                # exactly the defect class and never a legitimate repair.
                # Refused, counted, loud; the row stays what it was. A key
                # whose bytes really are wrong at this version is healed by
                # the owner's next (higher-version) keyframe or patch chain.
                held_version = int(self.active_versions[key])
                held_checksum = str(self.active_checksums[key])
                if manifest.new_version != self.active_versions[key]:
                    held_version = int(self._tail_versions[key])
                    held_checksum = str(self._tail_checksums[key])
                self._metrics["same_version_content_conflicts"] += 1.0
                count = self._metrics["same_version_content_conflicts"]
                if count <= 16.0 or count % 100.0 == 0.0:
                    _safe_print(
                        "[federated-relora] REFUSED same-version keyframe "
                        f"with different content for {key.wire_key} "
                        f"v{int(manifest.new_version)} (held "
                        f"{held_checksum[:12]} vs offered "
                        f"{str(manifest.new_checksum)[:12]}; "
                        f"held_version={held_version} total {int(count)}; "
                        f"held_id={self.active_identities.get(key, '?')[-72:]} "
                        f"offered_id={str(identity)[-72:]})",
                        flush=True,
                    )
                # Repair DEBT (Review 51f2 review #7): the producer
                # equivocated at this version, so nothing this receiver
                # holds or has staged for the key is trustworthy as a chain
                # base. Discard the queued/staged tail and require a
                # strictly higher root before any patch applies again --
                # the owner's self-heal (wrong-base evidence shortfalls)
                # mints exactly that. The active row stays as it was.
                self._poison_version(key, int(manifest.new_version))
                self._invalidate_patch_tail(key)
                return False
            else:
                # A keyframe is an independent repair root at a HIGHER
                # version than the active state (a re-delivery at the staged
                # tail version with the tail's own checksum falls through as
                # a harmless duplicate root). Discard any pending descendants
                # of the broken chain before admitting it.
                if key in self._repair_required:
                    self._invalidate_patch_tail(key)
                    self._repair_required.discard(key)
            if ":evl-" in identity:
                # Review EVL-client r5 #1: a relay artifact ("evl-cons-*" /
                # "evl-snap-*") re-served after an invalidation is a FRESH
                # staging; its old tombstone must not discard this one at
                # completion (same bytes either way -- idempotent).
                self._invalidated_ids.discard(identity)
            self._known[identity] = manifest.payload_sha256
            self._queued.append(artifact)
            self._queued_at.setdefault(identity, int(self._last_completed_step))
            if self._has_polled:
                self._enqueue_step[identity] = int(self._last_training_step)
            if key in self.priority_keys:
                # This composer's OWN artifact was produced on THIS clock:
                # its declared source step IS its arrival, so it activates
                # exactly at its declared activation step (the tracker's
                # cut and the owner's bank agree; Review round-2 P2).
                self._arrival_step[identity] = int(manifest.source_step)
            elif self._has_polled:
                self._arrival_step[identity] = int(self._last_training_step)
            self._tail_versions[key] = manifest.new_version
            self._tail_checksums[key] = manifest.new_checksum
            _offered = self._offered_authority(manifest)
            _tail_auth = (int(self._tail_terms.get(key, 0)), int(self._tail_lineage.get(key, 0)))
            if not self._lineage_known(manifest, identity):
                # unknown lineage (legacy relay): keep the held lineage under
                # the same term, none under a new term
                _offered = (_offered[0], _tail_auth[1] if _offered[0] == _tail_auth[0] else 0)
            if self._reroot_identity.get(key) == identity:
                # An accepted re-root (lineage/term/forced/lag) REPLACES the
                # held authority, downward included for an operator resync
                # or a restore (Review round-12: a max() kept an obsolete
                # lineage the accepted producer does not hold).
                self._tail_terms[key], self._tail_lineage[key] = _offered
                self._reroot_authority[key] = _offered
            else:
                # A chained artifact under the held authority never lowers it.
                self._tail_terms[key], self._tail_lineage[key] = max(_tail_auth, _offered)
            self._revision += 1
            self._metrics["staged"] += 1.0
            self._metrics["staged_bytes"] += float(artifact.wire_bytes)
            return True

    def _activation_delay_for(self, manifest) -> int:
        """The sender's intended activation delay, in steps; bounded for
        FOREIGN artifacts, exact for this composer's own keys."""
        import os as _os

        delay = max(0, int(manifest.activation_step) - int(manifest.source_step))
        if manifest.key in self.priority_keys:
            return delay
        try:
            cap = int(_os.environ.get("MESH_STATE_ACTIVATION_DELAY_MAX", "8") or 8)
        except (TypeError, ValueError):
            cap = 8
        return min(max(0, cap), delay)

    def _local_due_step(self, manifest, completed_step: int, *, record: bool = True) -> int:
        """The receiver-local step at which ``manifest`` may activate:
        the step it was staged here plus the sender's intended delay. An
        artifact first seen before this receiver ever polled (boot, resume)
        counts as staged at the first poll that sees it."""
        identity = str(manifest.idempotency_key)
        arrival = self._arrival_step.get(identity)
        if arrival is None:
            arrival = int(min(int(completed_step), int(self._last_training_step)))
            if record:
                self._arrival_step[identity] = arrival
        return int(arrival) + self._activation_delay_for(manifest)

    def _prepare_deadline_steps(self) -> int:
        import os as _os

        try:
            return max(1, int(_os.environ.get("MESH_STATE_PREPARE_DEADLINE_STEPS", "32") or 32))
        except (TypeError, ValueError):
            return 32

    def _priority_prepare_max(self) -> int:
        """Own-key artifacts submitted to prepare per poll AHEAD of the
        ready budget (rows 104-106): an owner's own fold artifact must never
        wait behind foreign state for a prepare slot."""
        import os as _os

        try:
            return max(0, int(_os.environ.get("MESH_STATE_PRIORITY_PREPARE_MAX", "8") or 8))
        except (TypeError, ValueError):
            return 8

    def _forget_arrival(self, identity, _default=None) -> None:
        identity = str(identity)
        self._arrival_step.pop(identity, None)
        self._enqueue_step.pop(identity, None)

    def _prune_arrival_steps(self) -> None:
        if len(self._arrival_step) <= 8192 and len(self._enqueue_step) <= 8192:
            return
        # Amortised (Review round-5 P3): a deep queue would otherwise rebuild
        # the live-identity set on every poll. The tick counts POLLS (it is
        # advanced in poll(); _submit_queued runs twice per poll).
        if int(getattr(self, "_prune_tick", 0)) % 64 != 1:
            return
        live: set[str] = set()
        for artifact in self._queued:
            live.add(str(artifact.manifest.idempotency_key))
        for entry in self._inflight.values():
            members = entry if isinstance(entry, tuple) else (entry,)
            for member in members:
                live.add(str(member.manifest.idempotency_key))
        for versions in self._ready.values():
            for prepared in versions.values():
                live.add(str(prepared.artifact.manifest.idempotency_key))
        self._arrival_step = {k: v for k, v in self._arrival_step.items() if k in live}
        self._enqueue_step = {k: v for k, v in self._enqueue_step.items() if k in live}

    def _submit_one(self, artifact, *, requeue_on_refuse: bool = True) -> bool:
        """Submit ONE artifact to the prepare transport on the receiver's
        clock. Returns False when the transport refused it (re-queued at
        the front unless the caller restores the batch itself)."""
        key = artifact.manifest.idempotency_key
        now = int(self._last_completed_step)
        try:
            submitted = self.transport.submit(
                key=key,
                source_step=now,
                source_epoch=artifact.manifest.membership_epoch,
                deadline_step=now + self._prepare_deadline_steps(),
                payload_bytes=artifact.wire_bytes,
                fn=lambda artifact=artifact: self.prepare(artifact),
                metadata={
                    "layer_index": artifact.manifest.key.layer_index,
                    "expert_id": artifact.manifest.key.expert_id,
                    "base_version": artifact.manifest.base_version,
                    "new_version": artifact.manifest.new_version,
                },
            )
        except Exception:  # noqa: BLE001 - r33 round 20: a raising hand-off (thread start) keeps
            # the artifact owned exactly like a refusal
            submitted = False
            _bump_metric(self._metrics, "submit_exceptions")
        if not submitted:
            if requeue_on_refuse:
                self._queued.appendleft(artifact)
            return False
        self._inflight[key] = artifact
        return True

    def prepare_slots(self) -> tuple[int, int]:
        """(S, P): the lane's FIXED semaphore of prepared states -- S ready +
        in-flight states overall (``MESH_STATE_READY_MAX`` capped by
        ``MESH_STATE_READY_HARD_CAP``) and P extra own-key slots
        (``MESH_STATE_PRIORITY_SLOTS``, default 16) that let an owner's own
        fold artifact go ahead of foreign state (rows 104-106) without ever
        exceeding a fixed total. b129 OOM RCA: the device budget
        (cuda_memory_guard) provisions (S + P) x per-key bytes at startup;
        nothing here reads device memory at runtime."""
        import os as _os

        hard_cap = max(1, int(_os.environ.get("MESH_STATE_READY_HARD_CAP", "512")))
        env = _os.environ.get("MESH_STATE_READY_MAX", "").strip()
        if env:
            hard_cap = min(hard_cap, max(1, int(env)))
        prio = max(0, int(_os.environ.get("MESH_STATE_PRIORITY_SLOTS", "16") or 16))
        return hard_cap, prio

    def _new_handle(self, artifact, value, pin: "_BatchPin | None" = None) -> PreparedExpertState:
        """Create an owner handle and acquire its semaphore slot(s)."""
        handle = PreparedExpertState(artifact=artifact, value=value, on_release=self._on_handle_release)
        with self._slot_lock:
            self._live_handles += 1
            if pin is None:
                self._slots_in_use += 1
            else:
                handle._batch_pin = pin
                pin.live += 1
                if pin.live == 1:
                    self._slots_in_use += pin.size
        return handle

    def _on_handle_release(self, handle: PreparedExpertState) -> None:
        pin = handle._batch_pin
        with self._slot_lock:
            self._live_handles -= 1
            if pin is None:
                self._slots_in_use -= 1
            else:
                pin.live -= 1
                if pin.live == 0:
                    self._slots_in_use -= pin.size

    def slots_in_use(self) -> int:
        with self._slot_lock:
            return int(self._slots_in_use)

    def _ready_occupancy(self, keys=None) -> int:
        """Prepared states the ready set PINS: a coalesced batch counts its
        full size while any member is still ready (members share storage)."""
        pins: set = set()
        count = 0
        for key, versions in self._ready.items():
            if keys is not None and key not in keys:
                continue
            for prepared in versions.values():
                pin = getattr(prepared, "_batch_pin", None)
                if pin is None:
                    count += 1
                elif id(pin) not in pins:
                    pins.add(id(pin))
                    count += int(pin.size)
        return count

    def resident_prepared_bytes(self) -> int:
        """CUDA bytes the ready set demonstrably holds right now: unique
        storages reachable from ready prepared values (a coalesced batch's
        storage counted once, in full). In-flight prepares count zero -- they
        may not have allocated yet. The device budget credits this at its
        (rare) checks; never on the admission path."""
        import dataclasses as _dc

        import torch as _torch

        with self._lock:
            roots = []
            for versions in self._ready.values():
                for prepared in versions.values():
                    if getattr(prepared, "released", False):
                        continue
                    value = prepared.value
                    if hasattr(value, "code_install"):
                        # only what prepare ALLOCATED (rows + decoded codes);
                        # never a path to shared bank/runtime objects
                        roots.append(value.code_install)
                        roots.append(getattr(value, "decoded", None))
                    else:
                        roots.append(value)
            occupancy = self._ready_occupancy()
        seen: set = set()
        storages: set = set()
        total = 0
        stack = list(roots)
        while stack:
            obj = stack.pop()
            if obj is None or id(obj) in seen or isinstance(obj, (str, bytes, bytearray, int, float, bool)):
                continue
            seen.add(id(obj))
            if isinstance(obj, _torch.Tensor):
                if obj.is_cuda:
                    storage = obj.untyped_storage()
                    if storage.data_ptr() not in storages:
                        storages.add(storage.data_ptr())
                        total += int(storage.nbytes())
                continue
            if isinstance(obj, dict):
                stack.extend(obj.values())
            elif isinstance(obj, (list, tuple, set, frozenset)):
                stack.extend(obj)
            else:
                if _dc.is_dataclass(obj) and not isinstance(obj, type):
                    stack.extend(getattr(obj, f.name, None) for f in _dc.fields(obj))
                if hasattr(obj, "__dict__"):
                    stack.extend(vars(obj).values())
        per_state = int(getattr(self, "_state_bytes_bound", 0) or 0)
        if per_state:
            total = min(total, occupancy * per_state)
        return total

    def set_state_bytes_bound(self, nbytes: int) -> None:
        """The shape-derived per-state upper bound (startup); caps the
        resident credit so it can never exceed what the slots provision."""
        self._state_bytes_bound = max(0, int(nbytes or 0))

    def max_cohort(self) -> int:
        """Largest cohort one poll can install (its merged copy is what the
        device budget's fixed merge headroom provisions)."""
        slots, prio = self.prepare_slots()
        return max(1, min(int(self.max_apply_per_poll), slots + prio))

    def _dynamic_ready_max(self) -> int:
        """The fixed semaphore S (see ``prepare_slots``)."""
        return self.prepare_slots()[0]

    def _measure_state_bytes(self, value) -> None:
        samples = getattr(self, "_state_bytes_samples", 0)
        if samples >= 8:
            return
        import torch as _torch

        seen: set = set()
        total = 0
        stack = [(value, 0)]
        visits = 0
        while stack and visits < 512:
            obj, depth = stack.pop()
            visits += 1
            if depth > 4 or id(obj) in seen:
                continue
            seen.add(id(obj))
            if isinstance(obj, _torch.Tensor):
                if obj.is_cuda:
                    total += obj.numel() * obj.element_size()
                continue
            if isinstance(obj, (list, tuple)):
                stack.extend((item, depth + 1) for item in obj)
            elif isinstance(obj, dict):
                stack.extend((item, depth + 1) for item in obj.values())
            elif hasattr(obj, "__dict__"):
                stack.extend(
                    (item, depth + 1) for item in vars(obj).values()
                )
        if total <= 0:
            return
        previous = getattr(self, "_state_bytes_estimate", 24 << 20)
        if samples == 0:
            estimate = total
        else:
            estimate = int(0.75 * previous + 0.25 * total)
        self._state_bytes_estimate = estimate
        self._state_bytes_samples = samples + 1
        self._metrics["state_bytes_estimate"] = float(estimate)

    def _keys_in_flight(self) -> set:
        """Expert keys with a prepare job already running or prepared."""
        keys = set()
        for entry in self._inflight.values():
            members = entry if isinstance(entry, tuple) else (entry,)
            for member in members:
                keys.add(member.manifest.key)
        for key, versions in self._ready.items():
            if versions:
                keys.add(key)
        return keys

    # ---- lineage re-roots (operator resync / higher writer term) ---------

    # ---- authority model (Review rounds 9-12, 2026-09-10) -----------------
    # An artifact's authority is the tuple (writer_term, lineage_epoch),
    # ordered lexicographically: a promotion (higher term) starts a new
    # lineage sequence; within a term, a lineage reset bumps the epoch. The
    # receiver's HELD authority is the max over the active row and the
    # staged tail (a staged root is already committed to). Relay-generated
    # artifacts from a relay that predates the lineage stamp carry lineage
    # 0 with a real term: their lineage is UNKNOWN, not inferior -- they
    # compare by term only and never lower the held lineage.
    @staticmethod
    def _offered_authority(manifest) -> tuple[int, int]:
        return (int(getattr(manifest, "writer_term", 0)), int(getattr(manifest, "lineage_epoch", 0)))

    @staticmethod
    def _lineage_known(manifest, identity) -> bool:
        return not (":evl-" in str(identity) and int(getattr(manifest, "lineage_epoch", 0)) == 0)

    def _held_authority(self, key: ExpertStateKey) -> tuple[int, int]:
        tail = (int(self._tail_terms.get(key, 0)), int(self._tail_lineage.get(key, 0)))
        if key in self._reroot_identity:
            # An accepted, not yet activated re-root REPLACES the active
            # authority (an operator resync / restore may lower it): the
            # staged root is the committed one, its producer's successors
            # must be admitted before it activates.
            return tail
        active = (int(self.active_terms.get(key, 0)), int(self.active_lineage.get(key, 0)))
        return max(active, tail)

    def _superseded(self, key: ExpertStateKey, manifest, identity) -> bool:
        """True for a keyframe whose authority is strictly BELOW the held
        one (an older root arriving late); unknown lineage compares by term."""
        held = self._held_authority(key)
        offered = self._offered_authority(manifest)
        if self._lineage_known(manifest, identity):
            return offered < held
        return offered[0] < held[0]

    def _held_term(self, key: ExpertStateKey, version: int) -> int:
        return self._held_authority(key)[0]

    def _held_lineage(self, key: ExpertStateKey, version: int) -> int:
        return self._held_authority(key)[1]

    @staticmethod
    def _lag_reroot_versions() -> int:
        import os as _os

        try:
            return max(0, int(_os.environ.get("MESH_STATE_LAG_REROOT_VERSIONS", "16") or 16))
        except (TypeError, ValueError):
            return 16

    def _reroot_reason(self, key: ExpertStateKey, manifest) -> str | None:
        """Why a keyframe at/above the active version re-roots ``key``:
        ``lineage`` (the owner's lineage epoch is strictly above the held
        one: adopt unconditionally), ``forced`` (operator resync), ``term``
        (a strictly higher writer term at that version), ``lag`` (repair
        debt and the head is more than MESH_STATE_LAG_REROOT_VERSIONS ahead:
        the chain is unrecoverable by patches). None = no re-root."""
        if manifest.kind != "keyframe":
            return None
        if int(manifest.new_version) < int(self.active_versions[key]):
            return None
        version = int(manifest.new_version)
        held = self._held_authority(key)
        offered = self._offered_authority(manifest)
        if offered[0] > held[0]:
            return "term"
        if (
            offered[0] == held[0]
            and offered[1] > held[1]
            and self._lineage_known(manifest, manifest.idempotency_key)
        ):
            return "lineage"
        if key in self._reroot_pending:
            return "forced"
        lag = self._lag_reroot_versions()
        if (
            lag > 0
            and key in self._repair_required
            and version - int(self.active_versions[key]) > lag
        ):
            return "lag"
        return None

    def _reroot_allowed(self, key: ExpertStateKey, manifest) -> bool:
        return self._reroot_reason(key, manifest) is not None

    def invalidate_pending(self, key: ExpertStateKey) -> bool:
        """Owner-side reset helper: drop this receiver's staged tail, queued
        descendants, poison and repair debt for ``key`` (the lineage reset
        keyframe about to be self-staged supersedes them)."""
        with self._lock:
            if key not in self.active_versions:
                return False
            self._invalidate_patch_tail(key)
            self._repair_required.discard(key)
            self._poison_floor.pop(key, None)
            self._reroot_identity.pop(key, None)
            self._reroot_authority.pop(key, None)
            self._root_cache = None
            self._revision += 1
            self._metrics["pending_invalidated_for_reset"] += 1.0
            return True

    def _accept_reroot(self, key: ExpertStateKey, manifest, identity: str) -> None:
        reason = self._reroot_reason(key, manifest) or "forced"
        forced = reason == "forced"
        # Discard the held tail/descendants and every debt for the key: this
        # root replaces the lineage. _invalidate_patch_tail sets repair
        # debt; the root itself retires it.
        self._invalidate_patch_tail(key)
        self._repair_required.discard(key)
        self._poison_floor.pop(key, None)
        self._invalidated_ids.discard(identity)
        self._known.pop(identity, None)
        self._reroot_identity[key] = identity
        self._reroot_pending.discard(key)
        if forced:
            self._reroot_forced.add(key)
        else:
            self._reroot_forced.discard(key)
        self._metrics["reroot_accepted"] += 1.0
        self._metrics[f"reroot_{reason}"] += 1.0
        if reason == "lineage":
            self._metrics["reset_adoptions"] += 1.0
        count = self._metrics["reroot_accepted"]
        if count <= 16.0 or count % 100.0 == 0.0:
            _safe_print(
                "[federated-relora] re-root accepted for "
                f"{key.wire_key} v{int(manifest.new_version)} "
                f"({'operator resync' if forced else reason + ' ' + str(int(manifest.lineage_epoch) if reason == 'lineage' else int(manifest.writer_term))}; "
                f"held v{int(self.active_versions[key])} "
                f"{str(self.active_checksums[key])[:12]} -> "
                f"{str(manifest.new_checksum)[:12]}; total {int(count)})",
                flush=True,
            )

    def drain_reroot_already_equal(self) -> set:
        """Keys whose resync proved the active state already equal to the
        relay's head since the last call (each reported once)."""
        with self._lock:
            keys, self._reroot_equal_keys = self._reroot_equal_keys, set()
        return keys

    def force_reroot(self, keys) -> int:
        """Operator resync (runtime_controls ``expert_repair.resync``): drop
        poison/repair debt and the staged tail for ``keys`` and report them
        as unknown (version -1) until the relay's absolute head installs.
        Returns the number of keys armed."""
        armed = 0
        with self._lock:
            for key in keys:
                if key not in self.active_versions:
                    continue
                self._invalidate_patch_tail(key)
                self._repair_required.discard(key)
                self._poison_floor.pop(key, None)
                self._reroot_identity.pop(key, None)
                self._reroot_authority.pop(key, None)
                self._reroot_pending.add(key)
                armed += 1
            if armed:
                self._root_cache = None
                self._revision += 1
                self._metrics["reroot_armed"] += float(armed)
        return armed

    def reroot_pending(self) -> int:
        with self._lock:
            return len(self._reroot_pending)

    def held_term(self, key: ExpertStateKey) -> int:
        with self._lock:
            return int(self.active_terms.get(key, 0))

    def held_lineage(self, key: ExpertStateKey) -> int:
        with self._lock:
            return int(self.active_lineage.get(key, 0))

    def reroot_identity_matches(self, key: ExpertStateKey, identity: str) -> bool:
        """Bridge fence hook: is ``identity`` the re-root stage() accepted?"""
        with self._lock:
            return (
                self._reroot_identity.get(key) == str(identity)
                or self._reroot_activated_identity.get(key) == str(identity)
            )

    def floors(self, key: ExpertStateKey) -> tuple[int, int]:
        """(version, lineage) this receiver already holds or has staged for
        ``key``: an owner minting a reset must exceed BOTH, or its own
        receiver refuses the reset (Review round-9 P1: received state from a
        previous process can sit above the bridge's counters)."""
        with self._lock:
            version = max(int(self.active_versions.get(key, -1)), int(self._tail_versions.get(key, -1)))
            return version, self._held_authority(key)[1]

    def has_pending_state(self, key: ExpertStateKey) -> bool:
        """True while a staged artifact for ``key`` has not activated.

        The staged tail runs ahead of the active version from stage() until
        activation (or invalidation resets it). An owner consults this
        before minting a repair keyframe: its own fold artifact still
        pending here means the coordinator's version is about to advance,
        and a keyframe minted now would claim that same version with the
        pre-fold bytes -- the collision the version-bump rule exists to
        prevent.
        """
        with self._lock:
            active = self.active_versions.get(key)
            tail = self._tail_versions.get(key, active)
            if active is None:
                return False
            if int(tail) != int(active):
                return True
            return key in self._keys_in_flight()

    def _take_submittable(self, limit: int, only_keys=None) -> list:
        """Pop up to `limit` artifacts whose prepare can actually succeed.

        `stage()` admits a patch against the TAIL of the queued chain, but
        `prepare` decodes against the state that is ACTIVE right now and
        raises if the base is not installed. Submitting a whole chain at once
        therefore fails every patch after the first, and each failure
        invalidates the tail and pins the key in `_repair_required` -- which
        is how a healthy fold pipeline turned into a repair storm with 95% of
        prepares failing and zero activations for a whole run.

        So a patch leaves the queue only when its base is the live state and
        no earlier artifact for the same key is still in flight. Successors
        simply wait for their predecessor to activate; nothing is dropped
        except patches the state has already moved past.
        """
        import os as _os

        grace = max(
            1, int(_os.environ.get("MESH_STATE_HELD_GRACE_STEPS", "32") or 32)
        )
        # Absolute hold bound in LOCAL steps (default 2 x fold_every = 64):
        # the effective threshold is max(grace, cap), so a genuinely lost
        # predecessor still heals after a bounded local wait even when the
        # grace is tuned low, and a high grace is honoured as-is.
        try:
            cap = int(_os.environ.get("MESH_STATE_HELD_ABANDON_STEPS", "64") or 64)
        except (TypeError, ValueError):
            cap = 64
        threshold = max(grace, cap)
        now = int(getattr(self, "_last_completed_step", 0))
        _train_now = int(getattr(self, "_last_training_step", now))
        queued_at = getattr(self, "_queued_at", None)
        if queued_at is None:
            queued_at = self._queued_at = {}
        held: list = []
        taken: list = []
        busy = self._keys_in_flight()
        while self._queued and len(taken) < limit:
            artifact = self._queued.popleft()
            manifest = artifact.manifest
            key = manifest.key
            identity = manifest.idempotency_key
            # Anything that reached the queue without stage() after the
            # first poll (direct re-queue, resume) is stamped on both clocks
            # at first sight here, O(1) per handled artifact (Review round-4
            # P2 / round-5 P3); existing stamps are kept.
            if identity not in self._enqueue_step:
                self._enqueue_step[identity] = _train_now
            if identity not in self._arrival_step:
                self._arrival_step[identity] = (
                    int(manifest.source_step) if key in self.priority_keys else _train_now
                )
            if only_keys is not None and key not in only_keys:
                # Not this pass's business: keep it exactly where it was,
                # with no ageing side effects.
                held.append(artifact)
                continue
            if manifest.kind != "patch":
                # A keyframe is an independent repair root: it decodes against
                # whatever is active, so it is always submittable.
                queued_at.pop(identity, None)
                taken.append(artifact)
                busy.add(key)
                continue
            active = self.active_versions.get(key)
            if active is not None and manifest.new_version <= active:
                # The state already moved past this patch. Its ancestor is
                # installed, so replaying it is a no-op at best.
                queued_at.pop(identity, None)
                self._forget_arrival(identity, None)
                self._metrics["superseded_patches"] = (
                    self._metrics.get("superseded_patches", 0.0) + 1.0
                )
                continue
            if key in busy:
                held.append(artifact)
                continue
            if (
                manifest.base_version != active
                or manifest.base_checksum != self.active_checksums.get(key)
            ):
                # Not yet (or never) applicable. Hold it: if its predecessor
                # is coming, this becomes submittable a poll or two later.
                # If it is NOT coming -- a patch lost in transit leaves a
                # permanent gap -- holding forever would grow the queue
                # without bound, so past the grace window the key goes to
                # repair and waits for a keyframe instead.
                #
                # The age is THIS consumer's steps since the patch was first
                # queued here (r5 repair storm, 2026-09-05): the old test
                # `now - manifest.source_step` subtracted the OWNER's fold
                # step from the CONSUMER's step -- boxes run 30-130 steps
                # apart, so every consumer more than `grace` steps ahead of
                # a key's owner abandoned a healthy held patch on arrival,
                # requested a keyframe, re-anchored its head and lost that
                # fold's evidence, every fold (~100 repairs/min fleet-wide).
                # First sight counts as the enqueue step for anything that
                # reached the queue without stage() (resume, direct
                # re-queue): a missing entry must age from now, not be
                # re-read as "now" on every poll and never abandon.
                enqueued = int(queued_at.setdefault(identity, now))
                if now - enqueued > threshold:
                    queued_at.pop(identity, None)
                    self._forget_arrival(identity, None)
                    self._invalidate_patch_tail(key)
                    self._metrics["repair_required"] += 1.0
                    self._metrics["abandoned_patches"] = (
                        self._metrics.get("abandoned_patches", 0.0) + 1.0
                    )
                    continue
                held.append(artifact)
                continue
            queued_at.pop(identity, None)
            taken.append(artifact)
            busy.add(key)
        # Preserve arrival order for everything left behind.
        for artifact in reversed(held):
            self._queued.appendleft(artifact)
        return taken

    def _retry_failed_result_obligations(self) -> None:
        """r33 round 27: retry (a) failed results whose member-tuple construction raised (the
        artifact is still in flight) and (b) members whose cleanup raised. One entry at a time,
        removed only after success; the first failure stops the pass (order and ownership kept)."""
        _keys = getattr(self, "_failed_result_retry", None)
        while _keys:
            # r33 round 28: an insertion-ordered dict (no fresh list/tuple/generator allocation on
            # registration); the head is popped ONLY when its handling reports success
            key = next(iter(_keys))
            error = _keys[key]
            try:
                handled = self._handle_failed_result(key, error)
            except Exception:  # noqa: BLE001
                break
            if not handled:
                break
            _keys.pop(key, None)
        _members = getattr(self, "_failed_cleanup_retry", None)
        while _members:
            member = _members[0]
            try:
                self._invalidate_patch_tail(member.manifest.key)
                _bump_metric(self._metrics, "repair_required")
            except Exception:  # noqa: BLE001
                break
            _members.pop(0)

    def _handle_failed_result(self, key, error) -> bool:
        """Terminal prepare failure for one in-flight key (single or coalesced group). Returns
        True when the key was handled (entry released), False when it must be retried (the entry
        stays in flight and is registered in `_failed_result_retry` -- a dict write, no fresh
        list/tuple/generator allocation on the recovery path)."""
        # A prepare failure's traceback reaches the worker frames that held
        # its partially prepared GPU tensors (and a cycle through the hand-off
        # ticket's future): detach it before it is recorded or retained.
        scrub_exception(error)
        artifact = self._inflight.get(key)
        if artifact is None:
            return True
        _frr = getattr(self, "_failed_result_retry", None)
        if _frr is None:
            _frr = self._failed_result_retry = {}
        is_group = isinstance(artifact, tuple)
        # r33 round 29: RELEASE LAST -- every fallible step (count, error record, member cleanup
        # iteration) runs while the entry is still owned by the in-flight map; a failure anywhere
        # registers the key for the next housekeeping pass and returns False
        try:
            count = len(artifact) if is_group else 1
            _bump_metric(self._metrics, "prepare_failures", count)
            try:
                self._recent_errors.append((key, repr(error) + " held_id=" + str(self.active_identities.get(key, "?"))[-72:]))
            except Exception:  # noqa: BLE001
                pass
            if is_group:
                for member in artifact:
                    self._cleanup_failed_member(member)
            else:
                self._cleanup_failed_member(artifact)   # no singleton tuple: nothing to allocate
        except Exception:  # noqa: BLE001
            # frame-free, tensor-free: this obligation can persist
            _frr[key] = error if isinstance(error, InstallErrorRecord) else install_error_record(error)
            return False
        self._inflight.pop(key, None)
        _frr.pop(key, None)
        return True

    def _cleanup_failed_member(self, member) -> None:
        """Per member, isolated: a failing cleanup (allocation inside the repair-tail invalidation)
        becomes a retained obligation, never an abort of the drain."""
        try:
            self._forget_arrival(str(member.manifest.idempotency_key), None)
            self._invalidate_patch_tail(member.manifest.key)
            _bump_metric(self._metrics, "repair_required")
        except Exception:  # noqa: BLE001
            _bump_metric(self._metrics, "prepare_failure_cleanup_failures")
            try:
                _fcr = getattr(self, "_failed_cleanup_retry", None)
                if _fcr is None:
                    _fcr = self._failed_cleanup_retry = []
                _fcr.append(member)
            except Exception:  # noqa: BLE001
                pass

    def _submit_queued(self) -> None:
        """r33 round 24: whatever this call took from the queue keeps an owner even when the
        submission logic raises midway (the artifacts not handed to the transport go back)."""
        taken: list = []
        if getattr(self, "_submit_restore_pending", False):
            # r33 round 30: a restoration that failed last time is retried FIRST (the snapshot is
            # still owned by the object); if it fails again nothing else runs this pass
            self._restore_queue_from_snapshot()
        snap = getattr(self, "_submit_snapshot", None)
        if snap is None:
            snap = self._submit_snapshot = []
        snap.clear()
        snap.extend(self._queued)   # everything owned by the queue at entry (container writes)
        self._submit_restore_pending = False
        try:
            self._submit_queued_inner(taken)
        except Exception:
            self._submit_restore_pending = True
            try:
                self._restore_queue_from_snapshot()
            except Exception:  # noqa: BLE001 - the snapshot stays: retried by the next pass
                pass
            raise
        snap.clear()

    def _restore_queue_from_snapshot(self) -> None:
        """r33 round 25/30: rebuild the queue from the entry snapshot -- entries that reached the
        transport are dropped, everything else keeps its original relative order, and anything
        queued during the call (re-offers) follows. Uses only persistent scratch containers
        (container writes), so a large queue needs no fresh allocation to recover."""
        snap = self._submit_snapshot
        ids = self._submit_scratch_ids
        extra = self._submit_extra
        ids.clear()
        for a in self._inflight.values():
            if isinstance(a, tuple):
                for m in a:
                    ids.add(id(m))
            else:
                ids.add(id(a))
        inflight_count = len(ids)
        for a in snap:
            ids.add(id(a))          # snapshot ids join the scratch set (after the in-flight ids)
        extra.clear()
        for q in self._queued:
            if id(q) not in ids:
                extra.append(q)
        # in-flight ids are the first `inflight_count` inserted; rebuild the scratch set as the
        # in-flight set only, then rebuild the queue in place
        ids.clear()
        for a in self._inflight.values():
            if isinstance(a, tuple):
                for m in a:
                    ids.add(id(m))
            else:
                ids.add(id(a))
        self._queued.clear()
        for a in snap:
            if id(a) not in ids:
                self._queued.append(a)
        for q in extra:
            self._queued.append(q)
        extra.clear()
        ids.clear()
        snap.clear()
        self._submit_restore_pending = False

    def _submit_queued_inner(self, taken: list) -> None:
        import os as _os

        coalesce = max(
            1, int(_os.environ.get("MESH_STATE_PREPARE_COALESCE", "1"))
        )
        # Backpressure on the quantity that actually consumes GPU memory:
        # decoded-but-unapplied states. Job-count caps both starved the
        # pipeline (jobs were the wrong unit) and, once jobs carried batches,
        # still failed to bound memory -- measured as an OOM at step 100 with
        # ~10 GB of prepared states outstanding. Excess artifacts simply wait
        # in `_queued` as CPU bytes; nothing is dropped.
        self._prune_arrival_steps()
        # Own-key artifacts first, AHEAD of the ready budget (rows 104-106):
        # the budget is a GPU-memory guard sized for foreign state; the
        # owner's own fold artifact (<= its key count, activates within its
        # delay) must never wait behind foreign artifacts for a prepare slot.
        prio_max = int(getattr(self, "_priority_left", 0))
        if self.priority_keys and prio_max > 0 and self._queued:
            # b129 OOM RCA: own-key prepares go ahead of the ready budget
            # (rows 104-106) but only into their own FIXED slots, so the
            # lane's total never exceeds S + P prepared states.
            _prio_slots = self.prepare_slots()[1]
            _own_outstanding = self._ready_occupancy(self.priority_keys) + sum(
                1
                for entry in self._inflight.values()
                for member in (entry if isinstance(entry, tuple) else (entry,))
                if member.manifest.key in self.priority_keys
            )
            prio_max = min(prio_max, max(0, _prio_slots - _own_outstanding))
        if self.priority_keys and prio_max > 0 and self._queued:
            group = self._take_submittable(prio_max, only_keys=self.priority_keys)
            taken.extend(group)
            for index, artifact in enumerate(group):
                if (
                    self.transport.pending_count >= self.transport.max_pending
                    or not self._submit_one(artifact, requeue_on_refuse=False)
                ):
                    # Nothing accepted from here on: put THIS artifact and
                    # every later member back, in their original order.
                    for pending in reversed(group[index:]):
                        self._queued.appendleft(pending)
                    break
                self._priority_left -= 1
                self._metrics["priority_prepares"] = (
                    self._metrics.get("priority_prepares", 0.0) + 1.0
                )
        ready_max = self._dynamic_ready_max()
        self._metrics["ready_budget"] = float(ready_max)
        self._metrics["effective_ready_cap"] = float(ready_max)
        ready_now = self.slots_in_use()
        inflight_est = sum(
            len(entry) if isinstance(entry, tuple) else 1
            for entry in self._inflight.values()
        )
        budget = ready_max - (ready_now + inflight_est)
        if budget <= 0:
            self._metrics["ready_backpressure"] = (
                self._metrics.get("ready_backpressure", 0.0) + 1.0
            )
            return
        if coalesce > 1:
            # ONE prepare job for up to `coalesce` artifacts. Each per-key job
            # pays ~170ms of mostly fixed overhead serialized on the shared
            # CUDA stream, capping activation at ~15/step against a ~70/step
            # need -- and keys only re-arm for their next fold on activation,
            # so this stage gated the whole fold pipeline.
            while (
                self._queued
                and self.transport.pending_count < self.transport.max_pending
                and budget > 0
            ):
                # Size the group to the REMAINING budget: the bound has to hold
                # across the whole poll, not just at its first iteration.
                take = min(coalesce, budget)
                group = self._take_submittable(take)
                taken.extend(group)
                if not group:
                    # Everything queued is waiting on a predecessor to
                    # activate. Retrying inside this poll cannot change that.
                    break
                job_key = (
                    "spb:"
                    + group[0].manifest.idempotency_key
                    + f"+{len(group)}"
                )
                group_tuple = tuple(group)   # r33 round 25: allocated BEFORE acceptance, reused for the closure and the record
                try:
                    submitted = self.transport.submit(
                        key=job_key,
                        source_step=int(self._last_completed_step),
                        source_epoch=group[0].manifest.membership_epoch,
                        deadline_step=int(self._last_completed_step) + self._prepare_deadline_steps(),
                        payload_bytes=sum(a.wire_bytes for a in group),
                        # One batched preparation for the group when the bridge
                        # offers it: the per-artifact loop pays a packing-kernel
                        # storm and a versions D2H sync per member, and that
                        # worker-thread time contends with training for the GIL.
                        # Falls back to the serial comprehension unchanged.
                        fn=(
                            (lambda group=group_tuple: self.prepare_many(group))
                            if self.prepare_many is not None
                            else (
                                lambda group=group_tuple: tuple(
                                    self.prepare(a) for a in group
                                )
                            )
                        ),
                        metadata={"coalesced": len(group)},
                    )
                except Exception:  # noqa: BLE001 - r33 round 20: the group keeps its ownership
                    submitted = False
                    _bump_metric(self._metrics, "submit_exceptions")
                if not submitted:
                    for a in reversed(group):
                        self._queued.appendleft(a)
                    break
                self._inflight[job_key] = group_tuple
                _bump_metric(self._metrics, "coalesced_jobs")
                _bump_metric(self._metrics, "coalesced_versions", max(0, len(group) - 1))
                budget -= len(group)
            if budget <= 0:
                self._metrics["ready_backpressure"] = (
                    self._metrics.get("ready_backpressure", 0.0) + 1.0
                )
            return
        while (
            self._queued
            and self.transport.pending_count < self.transport.max_pending
            and budget > 0
        ):
            batch = self._take_submittable(1)
            taken.extend(batch)
            if not batch:
                break
            artifact = batch[0]
            budget -= 1
            if not self._submit_one(artifact):
                break

    def poll(
        self,
        *,
        completed_step: int,
        training_step: int | None = None,
    ) -> tuple[ExpertStateManifest, ...]:
        # WS-B F7: with the split flag, applies selected under the lock run
        # AFTER it is released; `deferred` collects them. None = legacy
        # in-lock applies, byte-identical to history.
        deferred: list[PreparedExpertState] | None = (
            [] if self._recv_split else None
        )
        with self._lock:
            before_versions = dict(self.active_versions)
            before_coalesced = self._metrics.get("coalesced_versions", 0.0)
            # Per-poll service telemetry is reset here so an early exit never
            # reports the previous poll's installs as this poll's.
            self._metrics.update(poll_installed=0.0, poll_skipped_versions=0.0, poll_coalesced_versions=0.0,
                                 poll_queue_depth=float(len(self._queued) + sum(len(v) for v in self._ready.values())
                                                        + sum(len(v) if isinstance(v, tuple) else 1 for v in self._inflight.values())))
            # Held-patch ageing is measured against this.
            self._last_completed_step = int(completed_step)
            self._last_training_step = int(
                completed_step if training_step is None else training_step
            )
            if not self._has_polled:
                # Everything staged before the first poll (boot, resume)
                # arrives NOW on this receiver's clock, held successors
                # included.
                self._has_polled = True
                for _queued_artifact in self._queued:
                    _qid = str(_queued_artifact.manifest.idempotency_key)
                    self._enqueue_step.setdefault(_qid, int(self._last_training_step))
                    if _queued_artifact.manifest.key in self.priority_keys:
                        self._arrival_step.setdefault(_qid, int(_queued_artifact.manifest.source_step))
                    else:
                        self._arrival_step.setdefault(_qid, int(self._last_training_step))
            self._priority_left = self._priority_prepare_max()
            self._prune_tick = int(getattr(self, "_prune_tick", 0)) + 1
            # r33 round 33/34: retained rollbacks complete FIRST (before any submission, drain or
            # selection); their keys stay locked out of selection until they do
            self._run_rollback_obligations(None)
            self._submit_queued()
            # r33 round 26/27: housekeeping BEFORE the transport drain (nothing drained can be
            # stranded by it); obligations are consumed one at a time, in order, and the first
            # one that fails again stops the pass with itself and the suffix still queued
            self._retry_failed_result_obligations()
            ready, failed = self.transport.poll(completed_step=completed_step)
            for key, error in failed:
                self._handle_failed_result(key, error)
            for result in ready:
                # r33 round 23: the prepared objects are built BEFORE the in-flight entry is released;
                # an allocation failure re-queues the artifact(s) for another prepare (ownership kept)
                # and the remaining drained results are still processed
                artifact = self._inflight.get(result.key)
                if artifact is None:
                    continue
                built = None
                try:
                    if isinstance(artifact, tuple):
                        built = []
                        # b129 OOM RCA: coalesced members are views of ONE
                        # batch storage; any live member pins all of it, so
                        # the prepare semaphore charges the whole batch.
                        _pin = _BatchPin(len(artifact))
                        for member, value in zip(
                            artifact, result.value, strict=True
                        ):
                            identity = member.manifest.idempotency_key
                            if identity in self._invalidated_ids:
                                built.append((member, None))
                                continue
                            _handle = self._new_handle(member, value, _pin)
                            try:
                                built.append((member, _handle))
                            except BaseException:
                                _handle.release()
                                raise
                            _handle = None
                    else:
                        built = []
                        if result.key not in self._invalidated_ids:
                            _handle = self._new_handle(artifact, result.value)
                            try:
                                built.append((artifact, _handle))
                            except BaseException:
                                _handle.release()
                                raise
                            _handle = None
                        else:
                            built.append((artifact, None))
                except Exception:  # noqa: BLE001
                    # a partial build: every handle already created releases
                    # its slot before the artifacts are requeued
                    for _entry in (built or ()):
                        if _entry[1] is not None:
                            _entry[1].release()
                    built = _entry = None
                    _bump_metric(self._metrics, "prepare_result_allocation_failures")
                    self._inflight.pop(result.key, None)
                    for member in (artifact if isinstance(artifact, tuple) else (artifact,)):
                        self._queued.appendleft(member)
                    continue
                self._inflight.pop(result.key, None)
                _moved = 0
                try:
                    for member, prepared in built:
                        identity = member.manifest.idempotency_key
                        if prepared is None:
                            try:
                                self._invalidated_ids.discard(identity)
                                self._forget_arrival(str(identity), None)
                                _bump_metric(self._metrics, "discarded_invalidated")
                            except Exception:  # noqa: BLE001 - bookkeeping only
                                pass
                            _moved += 1
                            continue
                        try:   # r33 round 24: measurement is telemetry -- it never interrupts ownership transfer
                            self._measure_state_bytes(prepared.value)
                        except Exception:  # noqa: BLE001
                            _bump_metric(self._metrics, "measure_failures")
                        self._ready[member.manifest.key][
                            member.manifest.new_version
                        ] = prepared
                        _moved += 1   # `_ready` owns it now
                        _bump_metric(self._metrics, "prepared")
                except Exception:  # noqa: BLE001
                    # b129 OOM RCA (Review r22): every handle that did not reach
                    # `_ready` releases its slot; its artifact is requeued for
                    # another prepare (ownership kept, as r33 round 23)
                    _bump_metric(self._metrics, "prepare_result_transfer_failures")
                    for member, prepared in built[_moved:]:
                        if prepared is not None:
                            prepared.release()
                        self._queued.appendleft(member)
                prepared = member = None
            # b129 OOM RCA: the raw drained results (incl. invalidated
            # members that never became handles) must not outlive the drain.
            ready = failed = result = built = artifact = value = None

            activated: list[ExpertStateManifest] = []
            import os as _os

            # activation_cohort: batch this poll's applies into one merged
            # commit (launch-bound overhead was 82ms/step across ~77 singles).
            _cohort_batch = (
                []
                if (
                    _os.environ.get("MESH_ACTIVATION_COHORT", "0") == "1"
                    and getattr(self, "apply_many", None) is not None
                )
                else None
            )
            # (prepared, prev_version, prev_checksum) for every apply that is
            # deferred past its bookkeeping -- the rollback log for finding #4.
            _apply_log: list[tuple] = []
            _prio = self.priority_keys
            _order = (sorted(k for k in self.active_versions if k in _prio) + sorted(k for k in self.active_versions if k not in _prio)) if _prio else sorted(self.active_versions)
            for key in _order:
                if self._rollback_locked(key):   # r33 round 34: a key with a rollback owed is never
                    continue                     # re-selected until the rollback completed
                # r33 round 33: one key's selection failure (allocation, readiness = a device query)
                # never abandons the progress of the keys before it: the failure is contained per
                # key, this key's partial state is repaired, and the poll proceeds to deliver what
                # it already committed (later keys wait for the next poll)
                _sel_manifest = None
                _sel_bookkept = False
                _sel_log_len = len(_apply_log)
                _sel_def_len = len(deferred) if deferred is not None else 0
                _sel_cohort_len = len(_cohort_batch) if _cohort_batch is not None else 0
                try:
                  while len(activated) < self.max_apply_per_poll:
                    _sel_manifest = None
                    _sel_bookkept = False
                    _sel_log_len = len(_apply_log)
                    _sel_def_len = len(deferred) if deferred is not None else 0
                    _sel_cohort_len = len(_cohort_batch) if _cohort_batch is not None else 0
                    candidates = self._ready.get(key)
                    if not candidates:
                        break
                    activation_filter = getattr(self, "activation_filter", None)
                    if activation_filter is not None:
                        for version, candidate in tuple(candidates.items()):
                            if not activation_filter(candidate.artifact.manifest):
                                candidates.pop(version)
                                self._forget_arrival(str(candidate.artifact.manifest.idempotency_key), None)
                                self._metrics["activation_fenced"] = self._metrics.get("activation_fenced", 0.) + 1
                        if not candidates:
                            break
                    current = self.active_versions[key]
                    # Activation-time version fence (Review 51f2 review #1):
                    # a keyframe whose prepare outlived a higher install
                    # (prepare/apply TOCTOU) must never regress the row.
                    # Anything at or below the active version is stale
                    # here whatever it was at staging.
                    _reroot_id = self._reroot_identity.get(key)
                    for _stale_version in [
                        version
                        for version, _cand in tuple(candidates.items())
                        if int(version) <= int(current)
                        and (
                            _reroot_id is None
                            or _cand.artifact.manifest.idempotency_key != _reroot_id
                        )
                    ]:
                        _stale_cand = candidates.pop(_stale_version)
                        self._forget_arrival(str(_stale_cand.artifact.manifest.idempotency_key), None)
                        self._metrics["stale_at_activation"] += 1.0
                    if not candidates:
                        break
                    eligible = [
                        prepared
                        for prepared in candidates.values()
                        if (
                            prepared.artifact.manifest.kind == "keyframe"
                            or (
                                prepared.artifact.manifest.base_version == current
                                and prepared.artifact.manifest.base_checksum
                                == self.active_checksums[key]
                            )
                        )
                        and self._local_due_step(prepared.artifact.manifest, completed_step)
                        <= completed_step
                    ]
                    if not eligible:
                        if any(
                            self._local_due_step(prepared.artifact.manifest, completed_step)
                            <= completed_step
                            for prepared in candidates.values()
                        ):
                            self._metrics["activation_chain_blocked"] += 1.0
                        break
                    prepared = min(
                        eligible,
                        key=lambda value: value.artifact.manifest.new_version,
                    )
                    if not self.is_ready(prepared.value):
                        self._metrics["activation_late"] += 1.0
                        break
                    manifest = prepared.artifact.manifest
                    if _cohort_batch is not None or deferred is not None:
                        # Deferred/batched applies land AFTER the bookkeeping
                        # below advances; log the pre-advancement state so a
                        # failed apply can be rolled back instead of leaving
                        # the receiver claiming state that never installed
                        # (Review consolidated finding #4).
                        # Review round-13 P1: the previous AUTHORITY and
                        # identity travel with each entry (a per-key map
                        # was overwritten by the next selection in the
                        # same poll, so a rollback restored the wrong one).
                        # b129 OOM RCA: the log keeps the MANIFEST only -- a
                        # retained rollback obligation must never pin the
                        # prepared GPU state.
                        _apply_log.append(
                            (
                                _RollbackMember(manifest),
                                self.active_versions[key],
                                self.active_checksums[key],
                                int(self.active_terms.get(key, 0)),
                                int(self.active_lineage.get(key, 0)),
                                self.active_identities.get(key),
                                self._reroot_identity.get(key) == manifest.idempotency_key,
                            )
                        )
                    if _cohort_batch is not None:
                        _cohort_batch.append(prepared)
                    elif deferred is not None:
                        deferred.append(prepared)
                    else:
                      try:
                        try:
                            self.apply(prepared)
                        except CommittedInstallError as error:
                            # committed in the bank: the bookkeeping below
                            # must advance with it (Review round-14 P1)
                            self._metrics["post_commit_bookkeeping_errors"] += 1.0
                            self._recent_errors.append(("bookkeeping", repr(install_error_record(error))))
                        except Exception as error:  # noqa: BLE001 - r33 round 21/22/23: one key's apply
                            # failure (device error) never hides the activations already applied in
                            # this poll: the failed candidate LEAVES the ready set (never re-selected
                            # in this poll), its artifact goes back to the queue for another prepare
                            # on a later poll, and this key's activation is deferred. A FATAL error
                            # (bank corruption after a commit) propagates like the split paths do.
                            if getattr(error, "fatal", False):
                                raise
                            _bump_metric(self._metrics, "apply_exceptions")
                            try:
                                self._recent_errors.append(("apply", repr(install_error_record(error))))
                                for _v, _cand in list(candidates.items()):
                                    if _cand is prepared:
                                        candidates.pop(_v, None)
                                _art = getattr(prepared, "artifact", None)
                                if _art is not None:
                                    self._queued.appendleft(_art)
                            except Exception:  # noqa: BLE001
                                pass
                            break
                      finally:
                          # the install is done (or failed): the handle drops
                          # its device values and its slot, exactly once
                          prepared.release()
                    _sel_manifest = manifest
                    self.active_versions[key] = manifest.new_version
                    _sel_bookkept = True
                    self.active_checksums[key] = manifest.new_checksum
                    self.active_identities[key] = str(manifest.idempotency_key)
                    _act_auth = (int(self.active_terms.get(key, 0)), int(self.active_lineage.get(key, 0)))
                    _new_auth = self._offered_authority(manifest)
                    if not self._lineage_known(manifest, manifest.idempotency_key):
                        # Unknown lineage: the tail carries what this
                        # receiver learned for the root under its term (a
                        # stamped sibling may have raised it); else the
                        # active lineage under the same term; else none.
                        _tail_auth = (int(self._tail_terms.get(key, 0)), int(self._tail_lineage.get(key, 0)))
                        if _new_auth[0] == _tail_auth[0]:
                            _new_auth = (_new_auth[0], _tail_auth[1])
                        elif _new_auth[0] == _act_auth[0]:
                            _new_auth = (_new_auth[0], _act_auth[1])
                        else:
                            _new_auth = (_new_auth[0], 0)
                    if self._reroot_identity.get(key) == manifest.idempotency_key:
                        # a re-root replaces the active authority (downward
                        # included: operator resync, restore) with what this
                        # receiver LEARNED for the root (Review round-14).
                        _new_auth = self._reroot_authority.pop(key, _new_auth)
                        self.active_terms[key], self.active_lineage[key] = _new_auth
                    else:
                        self.active_terms[key], self.active_lineage[key] = max(_act_auth, _new_auth)
                    if self._reroot_identity.get(key) == manifest.idempotency_key:
                        self._reroot_identity.pop(key, None)
                        self._reroot_activated_identity[key] = str(manifest.idempotency_key)
                        self._metrics["reroot_activated"] += 1.0
                    self._root_cache = None
                    self._revision += 1
                    if manifest.kind == "keyframe":
                        self._repair_required.discard(key)
                    _due = self._local_due_step(manifest, completed_step, record=False)
                    # ownership moves to the apply list (or was released by
                    # the in-lock apply's finally): NOT a discard
                    candidates.take(manifest.new_version)
                    try:
                        _older = tuple(candidates)
                    except MemoryError:   # r33 round 32: superseded cleanup can wait for the next poll
                        _older = ()
                    for version in _older:
                        if version <= manifest.new_version:
                            _superseded = candidates.pop(version)
                            self._forget_arrival(str(_superseded.artifact.manifest.idempotency_key), None)
                    activated.append(manifest)
                    self._metrics["activated"] += 1.0
                    if key in self.priority_keys:
                        self._metrics["own_activated"] += 1.0
                    self._forget_arrival(str(manifest.idempotency_key), None)
                    self._metrics["activation_lag_steps"] += float(
                        max(0, int(completed_step) - int(_due))
                    )
                    if _cohort_batch is not None:
                        # one version per key per poll in cohort mode:
                        # merged commits must never carry duplicate rows.
                        break
                except Exception as _sel_error:  # noqa: BLE001
                    if getattr(_sel_error, "fatal", False):
                        raise
                    self._contain_selection_failure(
                        key, install_error_record(_sel_error), activated, _sel_manifest, _sel_bookkept,
                        _apply_log, _sel_log_len, deferred, _sel_def_len, _cohort_batch, _sel_cohort_len,
                    )
                    break
                if len(activated) >= self.max_apply_per_poll:
                    break
            if deferred is None:
                if _cohort_batch:
                    _cohort_record = None
                    try:
                        self.apply_many(_cohort_batch)
                    except Exception as error:  # noqa: BLE001
                        if getattr(error, "fatal", False):
                            raise
                        # b129 OOM RCA: never keep the exception (its frames
                        # hold the cohort and its merged copy on the GPU).
                        _cohort_record = install_error_record(error)
                    finally:
                        _cohort_size = len(_cohort_batch)
                        for _handle in _cohort_batch:
                            _handle.release()
                        _handle = None
                        _cohort_batch.clear()
                    if _cohort_record is not None:
                        # Bookkeeping advanced at selection; nothing landed
                        # past the committed prefix (a COMMITTED error keeps
                        # every activation). Roll back and route through
                        # repair (finding #4).
                        # r33 round 33: the rollback is a retained obligation until it completes
                        self._note_cohort_failure(_cohort_record, _cohort_size)
                        self._rollback_obligations.append(
                            (_apply_log, 0, _cohort_record)
                        )
                        self._run_rollback_obligations(activated)
                try:   # r33 round 20: admission after a successful activation never hides it
                    self._submit_queued()
                except Exception:  # noqa: BLE001
                    _bump_metric(self._metrics, "submit_queued_exceptions")
                try:   # r33 round 32: service telemetry never suppresses committed activations
                    self._record_poll_service(activated, before_versions, before_coalesced)
                except Exception:  # noqa: BLE001
                    _bump_metric(self._metrics, "poll_service_record_failures")
                try:
                    return tuple(activated)
                except MemoryError:
                    return activated
            self._applying = len(deferred) + (
                len(_cohort_batch) if _cohort_batch else 0
            )
        # WS-B F7: GPU applies OUTSIDE the receiver lock. Selection already
        # advanced active_versions/checksums under the lock; concurrent
        # stage() calls validate against those (correct: this is the state
        # that WILL be live before anything reads it -- _submit_queued and
        # the next selection both run under the lock, after these applies).
        # `_applying` keeps the in-flight installs visible to metrics()/
        # quiescence for the whole window.
        #
        # Finding #4: any apply failure here must UNDO the bookkeeping for
        # the failed item and everything after it (their claimed versions
        # never installed), or stage()/prepare would forever validate against
        # state that does not exist on the GPU.
        _failed_from: int | None = None
        # b129 OOM RCA: a frame-free InstallErrorRecord, never the exception
        # (`_apply_error = error` made exception -> traceback -> this frame ->
        # _cohort_batch a cycle that kept failed cohorts on the GPU).
        _apply_error: InstallErrorRecord | None = None
        try:
            for _index, prepared in enumerate(deferred):
                try:
                    self.apply(prepared)
                except CommittedInstallError as error:
                    # Review round-15 P1: THIS item is in the bank; its
                    # bookkeeping stands and the remaining selections still
                    # have to be applied (a break would report them
                    # activated without ever installing them).
                    _committed_record = install_error_record(error)
                    with self._lock:
                        self._metrics["post_commit_bookkeeping_errors"] += 1.0
                        self._recent_errors.append(("bookkeeping", repr(_committed_record)))
                    continue
                except Exception as error:  # noqa: BLE001
                    if getattr(error, "fatal", False):
                        # an integrity tripwire: nothing here may absorb it
                        raise
                    _failed_from = _index
                    _apply_error = install_error_record(error)
                    break
            if _apply_error is None and _cohort_batch:
                try:
                    self.apply_many(_cohort_batch)
                except Exception as error:  # noqa: BLE001
                    if getattr(error, "fatal", False):
                        raise
                    # Cohort mode routes every item through _cohort_batch
                    # (deferred stays empty), so the whole log rolls back
                    # (from the committed prefix of a partial cohort).
                    _apply_error = install_error_record(error)
                    _failed_from = len(deferred)
                    with self._lock:
                        self._note_cohort_failure(_apply_error, len(_cohort_batch))
        finally:
            for _handle in deferred:
                _handle.release()
            for _handle in (_cohort_batch or ()):
                _handle.release()
            _handle = None
            deferred.clear()
            if _cohort_batch:
                _cohort_batch.clear()
            with self._lock:
                try:
                    if _apply_error is not None:
                        # r33 round 33: the rollback is a retained obligation (no slice, no list
                        # rebuild); a rollback that fails is retried at the start of the next poll,
                        # the failed entries never reach the caller as activations, and
                        # `_applying` is reset whatever happened
                        self._rollback_obligations.append((_apply_log, int(_failed_from or 0), _apply_error))
                        self._run_rollback_obligations(activated)
                finally:
                    self._applying = 0
        with self._lock:
            try:   # r33 round 20
                self._submit_queued()
            except Exception:  # noqa: BLE001
                _bump_metric(self._metrics, "submit_queued_exceptions")
            try:   # r33 round 32
                self._record_poll_service(activated, before_versions, before_coalesced)
            except Exception:  # noqa: BLE001
                _bump_metric(self._metrics, "poll_service_record_failures")
        try:
            return tuple(activated)
        except MemoryError:
            return activated

    def _record_poll_service(self, activated, previous, coalesced_before):
        """Successful installs only; rollback failures cannot inflate service."""
        skipped = 0
        versions = dict(previous)
        for manifest in activated:
            old = versions.get(manifest.key, manifest.new_version - 1)
            skipped += max(0, int(manifest.new_version) - int(old) - 1)
            versions[manifest.key] = manifest.new_version
        self._metrics.update(
            poll_installed=float(len(activated)),
            poll_skipped_versions=float(skipped),
            poll_coalesced_versions=self._metrics.get("coalesced_versions", 0.0) - coalesced_before,
            poll_queue_depth=float(len(self._queued) + sum(len(v) for v in self._ready.values())
                                   + sum(len(v) if isinstance(v, tuple) else 1 for v in self._inflight.values())),
        )

    def _note_cohort_failure(self, record: InstallErrorRecord, size: int) -> None:
        """Telemetry for one failed cohort apply (caller holds _lock)."""
        global _PROCESS_FAILED_COHORTS
        _PROCESS_FAILED_COHORTS += 1
        _bump_metric(self._metrics, "failed_cohorts")
        _bump_metric(self._metrics, "failed_cohort_members", float(size))

    def _rollback_locked(self, key) -> bool:
        """r33 round 34: True while a retained rollback still covers this key."""
        obligations = getattr(self, "_rollback_obligations", None)
        if not obligations:
            return False
        for log, start, _error in obligations:
            j = int(start)
            while j < len(log):
                if log[j][0].artifact.manifest.key == key:
                    return True
                j += 1
        return False

    def _run_rollback_obligations(self, activated) -> None:
        """r33 round 33/34: run the retained rollbacks (log, start, error), in order. Caller holds _lock.

        A COMMITTED error (the bank holds the bytes) keeps its activations: only the record runs.
        Otherwise the failed entries of EVERY retained obligation are removed from `activated` in
        place (index loop, no rebuild) before any rollback is attempted, so they never reach the
        caller as activations even when the rollback fails; a failing rollback stops the pass with
        itself and the suffix retained (its keys stay locked out of selection, `rollback_pending`
        counts as pending work) and is retried at the start of the next poll."""
        obligations = getattr(self, "_rollback_obligations", None)
        if not obligations:
            return
        if activated:
            for log, start, error in obligations:
                if getattr(error, "committed", False):
                    continue
                i = len(activated) - 1
                while i >= 0:
                    _ident = activated[i].idempotency_key
                    j = int(start)
                    while j < len(log):
                        if log[j][0].artifact.manifest.idempotency_key == _ident:
                            del activated[i]
                            break
                        j += 1
                    i -= 1
        while obligations:
            log, start, error = obligations[0]
            try:
                self._rollback_failed_applies(log, error, start=int(start))
            except Exception:  # noqa: BLE001
                _bump_metric(self._metrics, "rollback_failures")
                return
            obligations.pop(0)

    def _rollback_failed_applies(
        self,
        failed: list[tuple["PreparedExpertState", int, str]],
        error: Exception,
        start: int = 0,
    ) -> set[str]:
        """Undo bookkeeping for applies that never landed. Caller holds _lock.

        Deferred (MESH_STATE_RECV_SPLIT) and batched (MESH_ACTIVATION_COHORT)
        applies advance active_versions/checksums at selection time; if the
        GPU apply then fails, the receiver would claim state that was never
        installed (Review consolidated finding #4). Revert each affected key
        to the last version that actually applied, then send it through the
        standard repair path (invalidate tail -> repair_required -> keyframe
        re-roots the chain).
        """
        dropped: set[str] = set()
        reverted: set[ExpertStateKey] = set()
        if getattr(error, "committed", False):
            # Review round-14 P1: the bank COMMITTED every member before the
            # bookkeeping failed; rewinding the receiver would make it
            # validate the next patches against a base the bank no longer
            # holds. Keep the activations, record the error.
            # b129 RCA: count the members whose bookkeeping actually failed
            # when the installer reports it (one failed member of a 256
            # cohort used to read as +256).
            _failed_members = getattr(error, "failed_members", None)
            self._metrics["post_commit_bookkeeping_errors"] += float(
                len(failed) - int(start)
                if _failed_members is None
                else int(_failed_members)
            )
            self._recent_errors.append(("bookkeeping", repr(error)))
            return dropped
        _i = int(start)
        while _i < len(failed):   # r33 round 33: iterate from `start` (no slice allocation)
            prepared, prev_version, prev_checksum, prev_term, prev_lineage, prev_identity, was_reroot = failed[_i]
            _i += 1
            manifest = prepared.artifact.manifest
            dropped.add(manifest.idempotency_key)
            key = manifest.key
            if key in self.priority_keys:
                # Review round-3 P2: the own-activation counter was credited
                # at selection; this install never landed.
                self._metrics["own_activated"] -= 1.0
                self._metrics["own_apply_failures"] += 1.0
            if key in reverted:
                # First (earliest) failed item per key carries the correct
                # pre-failure state; later chained items are descendants.
                continue
            reverted.add(key)
            self.active_versions[key] = prev_version
            self.active_checksums[key] = prev_checksum
            if prev_identity is None:
                self.active_identities.pop(key, None)
            else:
                self.active_identities[key] = str(prev_identity)
            self.active_terms[key] = int(prev_term)
            self.active_lineage[key] = int(prev_lineage)
            if was_reroot:
                # The accepted re-root failed to install (Review round-13
                # P1): its activation marker goes, the exact identity may
                # return, and a FORCED root re-arms the operator resync so
                # the next sync asks for the head again (a lineage/term root
                # is re-served through the repair debt taken below).
                if self._reroot_activated_identity.get(key) == manifest.idempotency_key:
                    self._reroot_activated_identity.pop(key, None)
                self._known.pop(manifest.idempotency_key, None)
                if key in self._reroot_forced:
                    self._reroot_forced.discard(key)
                    self._reroot_pending.add(key)
                    self._metrics["reroot_rearmed"] += 1.0
            self._root_cache = None
            self._revision += 1
        for key in reverted:
            self._invalidate_patch_tail(key)
            self._metrics["repair_required"] += 1.0
        self._metrics["apply_failures"] += float(len(failed) - int(start))
        self._recent_errors.append(("apply", repr(error)))
        return dropped

    def _contain_selection_failure(
        self, key, error, activated, manifest, bookkept, apply_log, log_len,
        deferred, def_len, cohort_batch, cohort_len,
    ) -> None:
        """r33 round 33: repair one key's partial selection state after its selection raised.

        Bookkept (versions advanced, install committed or logged): the manifest is delivered as an
        activation and the candidate leaves the ready set. Not bookkept: anything this iteration
        appended to the apply log / deferred / cohort lists is removed (the candidate stays ready
        for the next poll). Container writes only; every step is best effort."""
        _bump_metric(self._metrics, "activation_selection_exceptions")
        try:
            self._recent_errors.append(("activation", repr(error)))
        except Exception:  # noqa: BLE001
            pass
        try:
            if bookkept and manifest is not None:
                if not any(m is manifest for m in activated):
                    activated.append(manifest)
                candidates = self._ready.get(key)
                if candidates and manifest.new_version in candidates:
                    # bookkept: the handle's owner is its apply list (cohort /
                    # deferred) -- or, off those lists, nobody: release it
                    _handle = candidates.take(manifest.new_version)
                    _owned = any(
                        _handle is pending
                        for pending in (cohort_batch or ())
                    ) or any(_handle is pending for pending in (deferred or ()))
                    if not _owned:
                        _handle.release()
                self._forget_arrival(str(manifest.idempotency_key), None)
                return
            while len(apply_log) > log_len:
                apply_log.pop()
            if deferred is not None:
                while len(deferred) > def_len:
                    deferred.pop()
            if cohort_batch is not None:
                while len(cohort_batch) > cohort_len:
                    cohort_batch.pop()
        except Exception:  # noqa: BLE001
            _bump_metric(self._metrics, "activation_selection_repair_failures")

    def metrics(self) -> dict[str, float]:
        with self._lock:
            values = dict(self._metrics)
            values.update(
                {
                    "queued": float(len(self._queued)),
                    "inflight": float(len(self._inflight)),
                    "ready": float(
                        sum(len(values) for values in self._ready.values())
                    ),
                    "applying": float(self._applying),
                    "rollback_pending": float(len(getattr(self, "_rollback_obligations", None) or ())),   # r33 round 34
                    "experts_repair_required": float(len(self._repair_required)),
                }
            )
            activated = max(1.0, values.get("activated", 0.0))
            values["mean_activation_lag_steps"] = (
                values.get("activation_lag_steps", 0.0) / activated
            )
            # Per-artifact starvation signal for this composer's OWN keys
            # (Review round-2 P2): the oldest own artifact still queued /
            # in flight / ready, in local steps since arrival.
            own_ages: list[int] = []
            if self.priority_keys:
                now = int(self._last_training_step)
                seen: set[str] = set()
                for artifact in self._queued:
                    if artifact.manifest.key in self.priority_keys:
                        seen.add(str(artifact.manifest.idempotency_key))
                for entry in self._inflight.values():
                    members = entry if isinstance(entry, tuple) else (entry,)
                    for member in members:
                        if member.manifest.key in self.priority_keys:
                            seen.add(str(member.manifest.idempotency_key))
                for key, versions in self._ready.items():
                    if key in self.priority_keys:
                        for prepared in versions.values():
                            seen.add(str(prepared.artifact.manifest.idempotency_key))
                for ident in seen:
                    enqueued = self._enqueue_step.get(ident)
                    if enqueued is None:
                        # Before the first poll the clock is not live yet:
                        # report age 0 without persisting a step-0 stamp
                        # (Review round-6 P3).
                        if not self._has_polled:
                            own_ages.append(0)
                            continue
                        enqueued = self._enqueue_step.setdefault(ident, now)
                    own_ages.append(max(0, now - int(enqueued)))
            values["own_pending"] = float(len(own_ages))
            values["own_pending_max_age_steps"] = float(max(own_ages) if own_ages else 0)
            values.update(
                {
                    f"transport_{name}": value
                    for name, value in self.transport.metrics().items()
                }
            )
            return values

    def recent_errors(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._recent_errors)

    def close(self) -> None:
        self.transport.close(drain=False)
        with self._lock:
            # shutdown: every ready handle drops its values and its slot
            for versions in list(self._ready.values()):
                versions.clear()


class ExpertPatchChain:
    """Bounded owner-side patch history with deterministic repair selection."""

    def __init__(self, *, max_patches: int = 32, max_keyframes: int = 2) -> None:
        if max_patches < 1 or max_keyframes < 1:
            raise ValueError("patch-chain retention limits must be positive")
        self.max_patches = int(max_patches)
        self.max_keyframes = int(max_keyframes)
        self._patches: dict[ExpertStateKey, deque[ExpertStateArtifact]] = defaultdict(
            deque
        )
        self._keyframes: dict[ExpertStateKey, deque[ExpertStateArtifact]] = defaultdict(
            deque
        )
        self._known: dict[str, str] = {}
        self._lock = threading.RLock()

    def append(self, artifact: ExpertStateArtifact) -> bool:
        with self._lock:
            manifest = artifact.manifest
            identity = manifest.idempotency_key
            previous = self._known.get(identity)
            if previous is not None:
                if previous != manifest.payload_sha256:
                    return False
                return False
            target = (
                self._patches[manifest.key]
                if manifest.kind == "patch"
                else self._keyframes[manifest.key]
            )
            if target and manifest.new_version <= target[-1].manifest.new_version:
                raise ExpertStateError(
                    "expert-state history must advance monotonically"
                )
            if manifest.kind == "patch" and target:
                previous_manifest = target[-1].manifest
                if (
                    manifest.base_version != previous_manifest.new_version
                    or manifest.base_checksum != previous_manifest.new_checksum
                ):
                    raise ExpertStateError(
                        "expert patch does not extend the retained chain"
                    )
            target.append(artifact)
            self._known[identity] = manifest.payload_sha256
            limit = (
                self.max_patches
                if manifest.kind == "patch"
                else self.max_keyframes
            )
            while len(target) > limit:
                target.popleft()
            return True

    def repair(
        self,
        key: ExpertStateKey,
        *,
        base_version: int,
        base_checksum: str,
    ) -> tuple[ExpertStateArtifact, ...]:
        with self._lock:
            chain = []
            version = int(base_version)
            checksum = str(base_checksum)
            for artifact in self._patches.get(key, ()):
                manifest = artifact.manifest
                if manifest.base_version < version:
                    continue
                if (
                    manifest.base_version != version
                    or manifest.base_checksum != checksum
                ):
                    chain = []
                    break
                chain.append(artifact)
                version = manifest.new_version
                checksum = manifest.new_checksum
            if chain:
                return tuple(chain)
            keyframes = self._keyframes.get(key, ())
            candidates = [
                artifact
                for artifact in keyframes
                if artifact.manifest.new_version > base_version
            ]
            return (candidates[-1],) if candidates else ()

    def metrics(self) -> dict[str, float]:
        with self._lock:
            return {
                "patches": float(
                    sum(len(values) for values in self._patches.values())
                ),
                "keyframes": float(
                    sum(len(values) for values in self._keyframes.values())
                ),
                "retained_bytes": float(
                    sum(
                        artifact.wire_bytes
                        for collection in (self._patches, self._keyframes)
                        for values in collection.values()
                        for artifact in values
                    )
                ),
            }


class DoubleBufferedExpertState:
    """Minimal atomic-swap target for prepared immutable expert state."""

    def __init__(
        self,
        active: Mapping[ExpertStateKey, object],
        *,
        versions: Mapping[ExpertStateKey, int],
        checksums: Mapping[ExpertStateKey, str],
    ) -> None:
        if set(active) != set(versions) or set(active) != set(checksums):
            raise ValueError("double-buffered expert-state rosters must match")
        self._active = dict(active)
        self.versions = {key: int(value) for key, value in versions.items()}
        self.checksums = {key: str(value) for key, value in checksums.items()}

    def read(self, key: ExpertStateKey) -> object:
        return self._active[key]

    def apply(self, prepared: PreparedExpertState) -> None:
        manifest = prepared.artifact.manifest
        self._active[manifest.key] = prepared.value
        self.versions[manifest.key] = manifest.new_version
        self.checksums[manifest.key] = manifest.new_checksum
