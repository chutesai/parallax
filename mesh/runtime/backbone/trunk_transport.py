"""Relay transports for the syncer lane (track S3): the box side
(``RelayLearnerTransport`` = ``LearnerTransport``) and the syncer side
(``RelaySyncerTransport`` = ``SyncerTransport``) of
``ops/a0/SYNCER_BUILD_TRACKS_20260904.md``, over the ``Trunk*`` home RPCs
(``backbone.proto``, relay side ``trunk_home.py``).

INV-2: a box dials RELAYS only -- its regional relay, which forwards
envelopes to the fragment's home and pulls records / blobs / absolutes
through from it. Nothing here ever opens a connection to another box, and
a syncer dials the relay on its own host (the home of its fragments).

Wire dataclasses: ``mesh.runtime.trunk_syncer.wire`` (track S1a) when it is
importable, else the ``wire`` namespace the caller passes (any object with
``Envelope`` / ``VersionRecord`` / ``Checkpoint`` dataclasses carrying the
contract's field names); without either, plain dicts come back.

Lease (design section 7, contract of 2026-09-04; Review final review #3):
``lease()`` returns the FULL grant as a ``LeaseGrant`` -- an ``int`` (the
term, so ``int(transport.lease(...))`` keeps working) carrying ``holder``,
``token``, ``ttl_s``, ``expires_in_s``, ``expires_at``, ``reason``,
``generation`` (bumps on every term change). ONE layer owns renewal:
``TrunkSyncer`` calls ``renew_lease(credentials, fragments)`` /
``release_lease(credentials)``; the transport's background renewal is OFF
by default (``auto_renew=True`` only for callers without a renewing core).
Every write stamps (holder, term, token); a ``lease_lost`` refusal flips
``lease_lost`` / ``is_leader`` and fires ``on_lease_change``, and so does a
term change on a grant -- the core must abandon its rounds and in-flight
records on either.

Endpoints (Review final review #15): ``endpoint_order_for(endpoints,
node_id)`` gives every box a distinct local-first order (the caller lists
its regional relay first; the rest rotate by node id); ``poll_records`` and
``fetch_absolute`` SHARD across the whole list by (node, fragment) so blob
egress is served by every relay (each holds every blob within seconds of
the commit); a ``stale`` mirror answer (home unreachable) is retried on
the next endpoint before it is accepted, and is exposed as
``HeadTuple.stale`` / ``.authoritative_version`` so a learner never treats
it as a rollback.

Sends (S2 contract): ``send`` BLOCKS on the learner's side thread until
the relay answers, retrying transport failures and ``home_unreachable``
with backoff. A DEFINITE refusal (the relay answered and nothing durable
happened: sealed, duplicate_version, stale_term, stale_version,
packet_mismatch, packet_identity, malformed, too_large) raises
``TrunkSendRefused`` (``refused = True``, ``reason``), so the learner rolls
the offer back without an EF debit; ``reason == "sealed"`` stops offering.
Any UNCERTAIN outcome (no acknowledgement after every attempt) raises a
plain ``TrunkTransportError`` and the learner settles by disposition
(absence == late). The relay is idempotent by offer id: a ``duplicate``
ack is SUCCESS -- after a lost ack it means the first attempt landed and
the envelope is retained, so it must not roll the debit back. Definite
refusals are also recorded in ``refusals`` and handed to ``on_refused``.
``blocking=False`` keeps the fire-and-forget worker for callers that want
it (a full queue drops the NEWEST offer with a metric).

Publishing after a LOST reply: every phase is idempotent by (fragment,
version, record hash) -- a retry of the same record is ``duplicate`` /
``staged``; a RECOMPUTED record for a committed version is
``version_conflict`` and ``reconcile(fragment, version)`` tells the syncer
what landed (``committed`` + ``record_hash`` via ``version_state``), so it
can adopt the committed record from ``poll_records`` instead of forking.
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

from concurrent.futures import ThreadPoolExecutor

import collections
import contextlib
import importlib
import json
import os
from pathlib import Path
import logging
import math
import queue
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_home as th

logger = logging.getLogger(__name__)

__all__ = [
    "TrunkTransportError",
    "TrunkRefused",
    "CheckpointNotAuthentic",
    "TrunkSendRefused",
    "NotLeader",
    "HeadTuple",
    "LeaseGrant",
    "endpoint_order_for",
    "TERMINAL_SEND_REASONS",
    "default_wire",
    "RelayLearnerTransport",
    "RelaySyncerTransport",
]

_MAX_MESSAGE = 256 * 1024 * 1024
# Sealed outage.start_relay_majority (a learner's start with a silent minority of endpoints): what one
# silent endpoint may cost the start check, how often such an endpoint is asked again, and what one such
# later probe may cost.
PROTOCOL_CHECK_SILENT_BOUND_S = 5.0
PROTOCOL_RECHECK_EVERY_S = 10.0
PROTOCOL_RECHECK_BOUND_S = 2.0

_RETRYABLE = frozenset({
    grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.CANCELLED,
    grpc.StatusCode.UNKNOWN, grpc.StatusCode.INTERNAL, grpc.StatusCode.RESOURCE_EXHAUSTED,
})
class ByteStall(grpc.RpcError):
    """A blob-carrying response stream delivered no frame for ``stall_s`` (the
    byte-progress watchdog cancelled it). DEADLINE_EXCEEDED semantics: retryable,
    so the sharded read falls back to the rotating path (another relay)."""

    def __init__(self, what: str, stall_s: float, nbytes: int) -> None:
        super().__init__(f"{what}: no bytes for {stall_s:.0f}s ({nbytes} bytes received before the stall)")
        self._details = str(self.args[0])

    def code(self):
        return grpc.StatusCode.DEADLINE_EXCEEDED

    def details(self):
        return self._details


class ByteProgress:
    """Thread-safe byte progress of the transport's blob-carrying streams:
    ``bytes`` = every response frame's serialized size, counted AS IT ARRIVES
    (inside the RPC, before the fragment completes); ``last_at`` = monotonic
    time of the last frame (None before the first)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self.bytes = 0
        self.frames = 0
        self.last_at: float | None = None

    def note(self, nbytes: int) -> None:
        with self._lock:
            self.bytes += int(nbytes)
            self.frames += 1
            self.last_at = self._clock()

    def snapshot(self) -> dict:
        with self._lock:
            return {"bytes": int(self.bytes), "frames": int(self.frames), "last_at": self.last_at}


def _frame_bytes(frame: Any) -> int:
    size = getattr(frame, "ByteSize", None)
    if callable(size):
        try:
            return int(size())
        except Exception:  # noqa: BLE001 - a fake frame: count its payload
            pass
    return len(getattr(frame, "payload", b"") or b"")


# The largest response frame a relay sends on the blob reads (trunk_home._CHUNK): progress is observed
# per FRAME (gRPC exposes no sub-message progress), so a stall bound must cover one frame at the slowest
# supported link rate (``min_stall_for_rate``).
MAX_FRAME_BYTES = int(getattr(th, "_CHUNK", 4 * 1024 * 1024))


def min_stall_for_rate(bytes_per_s: float, *, frames: float = 2.0) -> float:
    """The least byte-stall bound that never cuts a stream at ``bytes_per_s``: ``frames``
    whole relay frames (MAX_FRAME_BYTES) at that rate."""
    return float(frames) * MAX_FRAME_BYTES / max(float(bytes_per_s), 1.0)


def watched_stream(call: Any, *, what: str, stall_s: float, progress: Any = None,
                   clock: Callable[[], float] = time.monotonic, poll_s: float | None = None):
    """Yield the frames of a gRPC response stream while a watchdog cancels the
    call when NO frame arrives for ``stall_s`` seconds (a dead link); a
    slow-but-steady stream is never cut off, whatever its size. Every frame's
    size is noted on ``progress`` as it arrives. A stall raises ``ByteStall``."""
    stall_s = float(stall_s)
    if not math.isfinite(stall_s) or stall_s <= 0:
        raise ValueError(f"byte stall bound must be finite and > 0, got {stall_s!r}")
    sinks = [p for p in (progress if isinstance(progress, (list, tuple)) else (progress,)) if p is not None]
    state = {"last": clock(), "stalled": False, "nbytes": 0}
    lock = threading.Lock()
    done = threading.Event()
    step = float(poll_s) if poll_s is not None else max(0.05, min(1.0, stall_s / 10.0))

    def watchdog() -> None:
        while not done.wait(step):
            with lock:
                idle = clock() - state["last"]
                if idle < stall_s:
                    continue
                state["stalled"] = True
            cancel = getattr(call, "cancel", None)
            if callable(cancel):
                try:
                    cancel()
                except Exception:  # noqa: BLE001
                    pass
            return

    thread = threading.Thread(target=watchdog, daemon=True, name=f"trunk-byte-watch-{what}")
    thread.start()
    exhausted = False
    try:
        iterator = iter(call)
        while True:
            try:
                frame = next(iterator)
            except StopIteration:
                break
            except grpc.RpcError as exc:
                with lock:
                    stalled = state["stalled"]
                if stalled:
                    raise ByteStall(what, stall_s, state["nbytes"]) from exc
                raise
            with lock:
                if state["stalled"]:
                    raise ByteStall(what, stall_s, state["nbytes"])
                state["last"] = clock()
                n = _frame_bytes(frame)
                state["nbytes"] += n
            for sink in sinks:
                sink.note(n)
            yield frame
        exhausted = True
        with lock:
            if state["stalled"]:
                # a cancelled fake/stub may end the stream instead of raising: never a partial success
                raise ByteStall(what, stall_s, state["nbytes"])
    finally:
        done.set()
        if not exhausted:
            # an early close (a parser that returned or raised mid-stream, a stall): never leave a call
            # with no deadline running behind us
            cancel = getattr(call, "cancel", None)
            if callable(cancel):
                try:
                    cancel()
                except Exception:  # noqa: BLE001
                    pass
        thread.join(timeout=5.0)


TERMINAL_SEND_REASONS = frozenset({
    "duplicate_version", "stale_term", "stale_version", "sealed", "malformed", "too_large",
    "packet_mismatch", "packet_identity", "not_home", "learner_limit_exceeded",
})


class TrunkTransportError(RuntimeError):
    """The relay could not be reached or answered outside the contract."""


class CheckpointNotAuthentic(TrunkTransportError):
    """A relay served a checkpoint that no registered home signed (no stored
    statement, a statement by an unregistered key, or one that does not cover
    the row and the payload bytes received). The home must not load it."""

    def __init__(self, fragment_id: int, version: int | None, reason: str) -> None:
        asked = "newest" if version is None else f"v{int(version)}"
        super().__init__(
            f"fragment {int(fragment_id)}: the checkpoint ({asked}) served by the relay is not authentic "
            f"and was refused: {reason}"
        )
        self.fragment_id = int(fragment_id)
        self.version = None if version is None else int(version)
        self.reason = str(reason)


class TrunkRefused(TrunkTransportError):
    """The relay refused with a reason (ack.reason)."""

    def __init__(self, reason: str, ack: Mapping[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = str(reason)
        self.ack = dict(ack or {})


class TrunkSendRefused(TrunkTransportError):
    """The relay DEFINITELY refused an envelope and nothing durable
    happened (S2's ``SendRefused`` duck type: ``refused`` + ``reason``)."""

    def __init__(self, reason: str, ack: Mapping[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = str(reason)
        self.refused = True
        self.ack = dict(ack or {})


class NotLeader(TrunkTransportError):
    """The home refused the term lease (held by another syncer, or the
    fragments span homes)."""

    def __init__(self, reason: str, grant: Mapping[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = str(reason)
        self.grant = dict(grant or {})


def default_wire():
    """``mesh.runtime.trunk_syncer.wire`` when present, else None."""
    try:
        return importlib.import_module("mesh.runtime.trunk_syncer.wire")
    except ImportError:
        return None


def endpoint_order_for(endpoints: Sequence[str], node_id: int, *, prefer_local: bool = True) -> list[str]:
    """A distinct endpoint order per box: the first entry (the box's
    regional relay) stays first when ``prefer_local``; the remaining entries
    rotate by ``node_id`` so identical fleet lists never all start at the
    same fallback and shard keys spread across relays."""
    eps = [str(e) for e in endpoints if str(e).strip()]
    if len(eps) <= 1:
        return eps
    if prefer_local:
        head, rest = eps[:1], eps[1:]
    else:
        head, rest = [], eps
    k = int(node_id) % len(rest) if rest else 0
    return head + rest[k:] + rest[:k]


class TrunkHomeNotReady(TrunkTransportError):
    """A new relay has not yet received its first home lease/genesis."""


class _OnlyStaleAnswers:
    """An endpoint's result in the majority start check: it answered, every answer stale."""


class TrunkProtocolMismatch(RuntimeError):
    fatal_protocol = True


class HeadTuple(tuple):
    """``(version, digest)`` -- the LearnerTransport contract -- carrying the
    relay's full answer: ``known`` (False before the first publish, when
    ``digest`` is the registered genesis digest or ""), ``sealed``, ``term``,
    ``retain_until``, ``home``, ``stale`` (a mirror that could not reach the
    home: never a rollback), ``authoritative_version`` (the home's head as
    that relay last learned it), ``endpoint`` (who answered)."""

    known: bool
    sealed: bool
    term: int
    retain_until: int
    home: str
    stale: bool
    authoritative_version: int
    endpoint: str

    def __new__(cls, info: Mapping[str, Any]) -> "HeadTuple":
        self = super().__new__(cls, (int(info["version"]), str(info["digest"])))
        self.known = bool(info.get("known", int(info["version"]) > 0))
        self.sealed = bool(info.get("sealed", False))
        self.term = int(info.get("term", 0))
        self.retain_until = int(info.get("retain_until", 0))
        self.home = str(info.get("home", ""))
        self.stale = bool(info.get("stale", False))
        self.authoritative_version = int(info.get("authoritative_version", info["version"]))
        self.endpoint = str(info.get("endpoint", ""))
        return self


class LeaseGrant(int):
    """The home's full lease grant as an ``int`` (the term): ``holder`` /
    ``holder_id``, ``token``, ``ttl_s``, ``expires_in_s``, ``expires_at``
    (transport clock), ``reason`` (granted | renewed | reclaimed),
    ``home``, ``generation`` (this transport's count of term changes)."""

    holder: int
    holder_id: int
    token: str
    ttl_s: float
    expires_in_s: float
    expires_at: float
    reason: str
    home: str
    generation: int

    def __new__(cls, info: Mapping[str, Any], *, generation: int = 0) -> "LeaseGrant":
        self = super().__new__(cls, int(info["term"]))
        self.holder = self.holder_id = int(info.get("holder_id", 0))
        self.token = str(info.get("token", ""))
        self.ttl_s = float(info.get("ttl_s", 0.0) or info.get("expires_in_s", 0.0))
        self.expires_in_s = float(info.get("expires_in_s", 0.0))
        self.expires_at = float(info.get("expires_at_local", 0.0))
        self.reason = str(info.get("reason", ""))
        self.home = str(info.get("home", ""))
        self.generation = int(generation)
        return self

    @property
    def term(self) -> int:
        return int(self)

    def credentials(self) -> dict:
        return {"holder": self.holder, "term": int(self), "token": self.token}

    @property
    def version(self) -> int:
        return self[0]

    @property
    def digest(self) -> str:
        return self[1]


# Sealed relay_tier_policy.wide_area.keepalive_s / keepalive_timeout_s of the run this process serves: set
# once by the learner's start (``use_keepalive``); empty: the 20 s ping with the library's time-out, as before.
_KEEPALIVE_OPTIONS: list[tuple[str, int]] = []


def use_keepalive(options) -> None:
    """Channel options (mesh.control.wide_area.keepalive_options) for every trunk channel built from now on."""
    _KEEPALIVE_OPTIONS[:] = list(options or ())


def _trunk_channel(endpoint: str):
    from .tls import make_grpc_channel
    return make_grpc_channel(
        endpoint,
        options=[
            ("grpc.max_send_message_length", _MAX_MESSAGE),
            ("grpc.max_receive_message_length", _MAX_MESSAGE),
            *(_KEEPALIVE_OPTIONS or [("grpc.keepalive_time_ms", 20000), ("grpc.keepalive_permit_without_calls", 1)]),
        ],
    )


def open_channels(endpoints: Sequence[str], *, parallel: int, wait_s: float = 10.0) -> dict[str, "grpc.Channel"]:
    """The trunk lane's channel to each of ``endpoints``, built at most ``parallel`` at once and waited for
    (bounded) until connected: what the transport would build one after the other on first use (sealed
    relay_tier_policy.wide_area.join_fanout). Hand the result to ``adopt_channels``; a channel that could
    not be built is left out and is built on first use as before."""
    todo = list(dict.fromkeys(str(e) for e in (endpoints or ()) if str(e).strip()))
    out: dict[str, grpc.Channel] = {}
    gate = threading.Semaphore(max(1, int(parallel)))

    def build(endpoint: str) -> None:
        with gate:
            try:
                channel = _trunk_channel(endpoint)
            except Exception:  # noqa: BLE001 - first use builds it and reports
                return
            out[endpoint] = channel
            future = grpc.channel_ready_future(channel)
            try:
                future.result(timeout=max(0.0, float(wait_s)))
            except grpc.FutureTimeoutError:
                pass
            finally:
                future.cancel()

    threads = [threading.Thread(target=build, args=(e,), name="trunk-open", daemon=True) for e in todo]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


class _Stubs:
    """Relay endpoints with a cached channel each; rotates on failure."""

    # Trunk seats (sealed legacy_trunk_home.relay_ids; unset: the list given at construction is dialled
    # as is, for life). ``_source`` returns the CURRENT list (a learner: every active relay of the signed
    # relay set); ``_resolve`` turns one entry into the address to dial now (a home: its seat's holder).
    _source: Callable[[], Sequence[str]] | None = None
    _resolve: Callable[[str], str] | None = None
    _on_move: Callable[[], None] | None = None      # called (own thread) when an entry's address changed

    def __init__(self, endpoints: Sequence[str] | None, *, stub: Any = None) -> None:
        self._static = [str(e) for e in (endpoints or ()) if str(e).strip()]
        self._fixed = stub
        if not self._static and stub is None:
            raise TrunkTransportError("a relay transport needs relay endpoints (INV-2: relays only)")
        self._channels: dict[str, grpc.Channel] = {}
        self._index = 0
        self._lock = threading.Lock()
        self._last_address: dict[str, str] = {}

    @property
    def endpoints(self) -> list[str]:
        source = self._source
        if source is not None:
            try:
                current = [str(e) for e in source() if str(e).strip()]
            except Exception:  # noqa: BLE001 - keep the last list
                current = []
            if current and current != self._static:
                self._static = current
        return self._static

    @endpoints.setter
    def endpoints(self, value: Sequence[str]) -> None:
        # assignment kept working (it did before the list became a property): the list dialled from now on
        self._static = [str(e) for e in (value or ()) if str(e).strip()]

    def use_seats(self, *, source: Callable[[], Sequence[str]] | None = None,
                  resolve: Callable[[str], str] | None = None, on_move: Callable[[], None] | None = None) -> None:
        self._source = source
        self._resolve = resolve
        self._on_move = on_move

    def _address(self, endpoint: str) -> str:
        resolve = self._resolve
        if resolve is None:
            return endpoint
        try:
            address = str(resolve(endpoint))
            previous = self._last_address.get(endpoint)
            self._last_address[endpoint] = address
            if previous is not None and previous != address and self._on_move is not None:
                threading.Thread(target=self._on_move, name="trunk-seat-moved", daemon=True).start()
            return address
        except Exception as exc:  # noqa: BLE001 - no holder with an address right now
            last = self._last_address.get(endpoint)
            if last is None:
                raise TrunkTransportError(f"relay {endpoint} has no current address: {exc}") from exc
            return last

    @property
    def current(self) -> str:
        if not self.endpoints:
            return "<stub>"
        return self.endpoints[self._index % len(self.endpoints)]

    def stub(self):
        if self._fixed is not None:
            return self._fixed
        return self._stub_for_endpoint(self.current)

    def _stub_for_endpoint(self, endpoint):
        endpoint = self._address(endpoint)
        with self._lock:
            channel = self._channels.get(endpoint)
            if channel is None:
                channel = _trunk_channel(endpoint)
                self._channels[endpoint] = channel
        return pb_grpc.BackboneStub(channel)

    def adopt(self, channels: Mapping[str, Any]) -> None:
        """Take channels opened by ``open_channels`` (by the address dialled); one already held is kept and
        the offered one closed."""
        with self._lock:
            for endpoint, channel in channels.items():
                if endpoint in self._channels:
                    channel.close()
                else:
                    self._channels[endpoint] = channel

    def rotate(self) -> None:
        with self._lock:
            self._index += 1

    def stub_at(self, index: int):
        """The stub for a fixed endpoint index (sharded reads)."""
        if self._fixed is not None or not self.endpoints:
            return self.stub()
        # Concurrent fragment polls must not temporarily rewrite the shared
        # failover cursor: another RPC could then use the wrong home.
        return self._stub_for_endpoint(self.endpoints[int(index) % len(self.endpoints)])

    def close(self) -> None:
        with self._lock:
            for channel in self._channels.values():
                channel.close()
            self._channels.clear()


class _Base:
    # no receipt log unless __init__ finds one configured (a transport built without __init__ has none)
    _receipt_log_dir: str = ""

    def __init__(
        self, endpoints: Sequence[str] | None, *, run_id: str, wire: Any = None,
        stub: Any = None, timeout_s: float = 120.0, max_attempts: int = 3,
        backoff_s: float = 0.5, backoff_max_s: float = 30.0,
    ) -> None:
        self.run_id = str(run_id)
        self.wire = wire if wire is not None else default_wire()
        self._stubs = _Stubs(endpoints, stub=stub)
        self.shard_reads = True
        self._last_head: dict = {}
        self.timeout_s = float(timeout_s)
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_s = float(backoff_s)
        self.backoff_max_s = float(backoff_max_s)
        self.metrics: dict[str, float] = {}
        self._metrics_lock = threading.Lock()
        # In-RPC byte progress (join D5 interface, 2026-09-23): under a byte-stall policy the
        # blob-carrying reads (fetch_absolute, poll_records) run WITHOUT a size-derived deadline
        # and a watchdog cancels a stream that delivers no frame for the stall bound -- the stall
        # timer resets on bytes, not on completed fragments. The policy is PER THREAD
        # (``blob_policy``: a join lane's hydrate workers), so the learner's concurrent poll
        # thread keeps its fixed deadline and its bytes never count as the lane's progress. The
        # process default is MESH_TRUNK_FETCH_STALL_S (unset/0 = the legacy fixed ``timeout_s``).
        raw = str(os.environ.get("MESH_TRUNK_FETCH_STALL_S", "") or "").strip()
        stall = float(raw) if raw else 0.0
        if not math.isfinite(stall) or stall < 0:
            raise ValueError(f"MESH_TRUNK_FETCH_STALL_S must be a finite number >= 0, got {raw!r}")
        self.byte_stall_s: float | None = stall if stall > 0 else None
        # the env-enabled path's finite overall bound (a peer trickling frames under the stall bound can
        # never hold a read forever): MESH_TRUNK_FETCH_MAX_S, default 6 h
        raw_max = str(os.environ.get("MESH_TRUNK_FETCH_MAX_S", "") or "").strip()
        fetch_max = float(raw_max) if raw_max else 21600.0
        if not math.isfinite(fetch_max) or fetch_max <= 0:
            raise ValueError(f"MESH_TRUNK_FETCH_MAX_S must be a finite number > 0, got {raw_max!r}")
        self.fetch_max_s: float = fetch_max
        self.byte_progress = ByteProgress()
        self._policy = threading.local()
        self._last_stream_call = threading.local()
        self._auth = None
        self._record_proofs: dict[str, dict[str, Any]] = {}
        self._receipt_log_dir: str = ""              # off; a proof driver turns it on with log_receipts_to()
        self._receipt_lock = threading.Lock()
        self._version_receipts_logged: set[tuple[int, int]] = set()

    def use_seats(self, *, source: Callable[[], Sequence[str]] | None = None,
                  resolve: Callable[[str], str] | None = None, on_move: Callable[[], None] | None = None) -> None:
        """Sealed ``legacy_trunk_home.relay_ids`` (mesh.runtime.trunk_seats): take the relay list
        and/or each relay's address from the signed relay set instead of the construction list.
        ``on_move`` runs on its own thread when an entry's address changed (a home: take the lease
        from the relay that now holds its seat, without waiting for the next renewal)."""
        self._stubs.use_seats(source=source, resolve=resolve, on_move=on_move)
        commit = getattr(self, "_commit_stubs", None)
        if commit is not None and commit is not self._stubs:
            commit.use_seats(source=source, resolve=resolve)

    def adopt_channels(self, channels: Mapping[str, Any]) -> None:
        """Use channels that ``open_channels`` opened ahead (sealed wide_area.join_fanout)."""
        self._stubs.adopt(channels)

    def stub_for(self, endpoint: str):
        """A stub on this transport's channel to one relay endpoint (another lane riding on the connection)."""
        return self._stubs._stub_for_endpoint(str(endpoint))

    def record_proofs(self) -> dict[str, dict[str, Any]]:
        """Copy of all home Ed25519 record proofs received from ``RECORD_PROOFS_TRAILER``."""
        with self._metrics_lock:
            return dict(self._record_proofs)

    def record_terms_verified(self) -> bool:
        """True when every record ``poll_records`` returns carries a registered home's signature over
        the whole record, its term included, that this transport verified (trunk auth with registered
        home keys). The learner's term rule then believes signed terms only."""
        check = getattr(getattr(self, "_auth", None), "record_terms_verified", None)
        return bool(callable(check) and check() is True)

    def terms_granted(self) -> bool:
        """True when records are also held to the validators' term grants (sealed
        ``legacy_trunk_home.signed_terms``): the verified term then comes from grants and signed
        records only, and a head's unsigned term is not even a hint."""
        return self.record_terms_verified() and getattr(getattr(self, "_auth", None), "term_grants", None) is not None

    def granted_term(self, fragment_id: int) -> int:
        """The highest term of ``fragment_id`` this process verified a validators' grant for (0: none,
        or terms are not granted in this run)."""
        book = getattr(getattr(self, "_auth", None), "term_grants", None)
        return int(book.term(int(fragment_id))) if book is not None else 0

    TERM_AVOID_S = 300.0

    def avoid_relay(self, endpoint: str, seconds: float | None = None) -> None:
        """Sealed ``legacy_trunk_home.signed_terms``: this process's reads leave ``endpoint`` for a while. It
        sent a grant the validators did not sign, handed out a record at a term not granted to its
        signer, or goes on naming a deposed home. Not for ever: a relay that was only behind a takeover
        catches up. While every endpoint is avoided, none is (a learner must read somewhere)."""
        if not endpoint:
            return
        with self._metrics_lock:
            self.__dict__.setdefault("_avoid_until", {})[str(endpoint)] = time.monotonic() + float(
                self.TERM_AVOID_S if seconds is None else seconds)
        self._record("relays_avoided_for_term")

    def _avoided(self, endpoint: str) -> bool:
        until = self.__dict__.get("_avoid_until")
        if not until:
            return False
        now = time.monotonic()
        live = {e for e, t in until.items() if t > now}
        return str(endpoint) in live and len(live & set(self._stubs.endpoints)) < len(self._stubs.endpoints)

    def _head_order(self, n: int) -> list[int]:
        """The offsets from the rotating cursor in which head calls try the endpoints: as they are, with
        the endpoints this process avoids (``avoid_relay``) moved to the end."""
        order = list(range(n))
        if self.__dict__.get("_avoid_until") and self._stubs.endpoints:
            order.sort(key=lambda i: self._avoided(self._stubs.endpoints[(self._stubs._index + i) % n]))
        return order

    def note_term_refusal(self, endpoint: str, fragment_id: int, reason: str, detail: str = "") -> bool:
        """Sealed ``legacy_trunk_home.signed_terms``: a relay said something about a fragment's term
        that the validators' grants this process verified do not bear out. Counted by reason, and
        said BY THE RELAY'S NAME in one line (``trunk_TERM_REFUSED={...}``), at most once a minute
        per (relay, fragment, reason): a relay repeating it on every poll fills no log. True when
        the line was said now."""
        self._record(f"term_refused:{reason}")
        key, now = (str(endpoint), int(fragment_id), str(reason)), time.monotonic()
        with self._metrics_lock:
            said = self.__dict__.setdefault("_term_refusals_said", {})
            if now - said.get(key, float("-inf")) < 60.0:
                return False
            if len(said) >= 4096:
                said.clear()
            said[key] = now
        line = "trunk_TERM_REFUSED=" + json.dumps(
            {"relay": str(endpoint), "fragment": int(fragment_id), "reason": str(reason), "detail": str(detail)[:240],
             "granted_term": int(self.granted_term(int(fragment_id))), "node": int(getattr(self, "node_id", 0) or 0)},
            sort_keys=True)
        print(line, flush=True)
        logging.getLogger("mesh.trunk.term").warning(line)
        return True

    def _take_head_grants(self, call: Any, endpoint: str = "") -> None:
        """Grants a relay sent with a head reply: each proves itself or is dropped, and a grant that
        does not prove itself is said by the name of the relay that sent it (``note_term_refusal``)."""
        import base64
        from mesh.runtime.backbone.trunk_auth import TERM_GRANTS_TRAILER

        book = getattr(getattr(self, "_auth", None), "term_grants", None)
        if book is None:
            return
        try:
            for mk, mv in (call.trailing_metadata() or ()):
                if str(mk).lower() != TERM_GRANTS_TRAILER or len(str(mv)) > 8192:
                    continue
                for name, b64 in list(json.loads(str(mv)).items())[:8]:
                    try:
                        book.offer(base64.b64decode(str(b64), validate=True))
                        self._record("head_grants_verified")
                    except Exception as exc:  # noqa: BLE001 - not a grant of this run
                        self._record("head_grants_refused")
                        try:
                            fragment = int(str(name).split(":", 1)[0])
                        except ValueError:
                            fragment = -1
                        split = type(exc).__name__ == "TermSplit"
                        if not split:
                            self.avoid_relay(endpoint)
                        self.note_term_refusal(
                            endpoint, fragment, "term_split" if split else "forged_grant",
                            f"the relay sent a grant named {str(name)[:40]!r} that "
                            + ("contradicts a grant already held" if split else "a quorum of the run's validators did not sign")
                            + f": {str(exc)[:120]}")
        except Exception:  # noqa: BLE001 - a malformed trailer is no grant
            self._record("head_grants_refused")

    def log_receipts_to(self, directory: str | os.PathLike) -> None:
        """Append this transport's signed version receipts and relay acknowledgements to
        ``directory/receipts_<pid>.jsonl``. Off unless called: nothing in the environment turns it on."""
        self._receipt_log_dir = str(directory or "").strip()

    def _append_receipt_record(self, payload: Mapping[str, Any]) -> None:
        if not self._receipt_log_dir:
            return
        try:
            d = Path(self._receipt_log_dir)
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"receipts_{os.getpid()}.jsonl"
            line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
            with self._receipt_lock:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception as exc:
            logger.warning("trunk learner transport: failed writing receipt log: %s", exc)

    def _sign_version_receipt(self, rec_d: Mapping[str, Any], proof_obj: Mapping[str, Any] | None) -> dict[str, Any] | None:
        auth = self._auth
        if auth is None or not hasattr(auth, "seed") or not hasattr(auth, "pubkey"):
            return None
        from nacl.signing import SigningKey
        fid = int(rec_d["fragment_id"])
        ver = int(rec_d["version"])
        accepted_oids = sorted(
            str(c["offer_id"])
            for c in (rec_d.get("contributors") or ())
            if str(c.get("disposition", "")) == "accepted"
        )
        body = {
            "run_id": str(self.run_id),
            "fragment_id": fid,
            "version": ver,
            "digest": str(rec_d["digest"]),
            "blob_cid": str(rec_d.get("blob_cid", "")),
            "kind": str(rec_d["kind"]),
            "accepted_offer_ids": accepted_oids,
            "learner_node_id": int(getattr(auth, "node_id", getattr(self, "node_id", 0))),
            "learner_pubkey_hex": bytes(auth.pubkey).hex(),
        }
        preimage = b"mesh-trunk-learner-receipt-v1\0" + json.dumps(
            body, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        sig_hex = SigningKey(bytes(auth.seed)).sign(preimage).signature.hex()
        out = dict(body)
        out["type"] = "version_receipt"
        out["ts_ms"] = int(time.time_ns() // 1_000_000)
        out["learner_sig_hex"] = sig_hex
        if isinstance(proof_obj, Mapping):
            out["proof"] = dict(proof_obj)
        return out

    def stub(self):
        """The relay stub for the current endpoint (rotates on failure).
        Callers outside this module (the syncer home's assignment poll) use
        this instead of reaching into ``_stubs``."""
        if self._protocol_unverified:
            self._skip_unverified()      # never an endpoint that has not passed the start check
        return self._stubs.stub()

    def stream_progress(self) -> dict:
        """{bytes, frames, last_at} of every blob-carrying stream so far (counted in-RPC)."""
        return self.byte_progress.snapshot()

    @contextlib.contextmanager
    def blob_policy(self, *, stall_s: float, progress: Any = None, max_s: Callable[[], float | None] | None = None):
        """For the CALLING thread only: blob reads under the byte watch (``stall_s``), their
        frames also noted on ``progress``, the RPC deadline ``max_s()`` seconds (the caller's
        overall ceiling, re-read per call; finite; default ``fetch_max_s``)."""
        stall_s = float(stall_s)
        if not math.isfinite(stall_s) or stall_s <= 0:
            raise ValueError(f"blob_policy stall_s must be finite and > 0, got {stall_s!r}")
        previous = getattr(self._policy, "value", None)
        self._policy.value = (stall_s, progress, max_s)
        try:
            yield self
        finally:
            self._policy.value = previous

    def _blob_stream(self, method: Callable[..., Any], request: Any, *, what: str):
        """Issue a blob-carrying server-streaming read: the calling thread's ``blob_policy``,
        else the process default (``byte_stall_s``: no deadline + the byte watch), else the
        legacy fixed deadline."""
        policy = getattr(self._policy, "value", None)
        # Sealed relay_egress_budget: a learner names its node id on blob-carrying reads (not proof; the
        # relay counts the address too). Without the key no header is sent and the calls are unchanged.
        reader = str(getattr(self, "reader_id", "") or "")
        md = [("x-mesh-trunk-reader", reader)] if reader else []
        if what == "fetch_absolute" and bool(getattr(self, "accept_zstd_absolute", False)):
            # sealed publication_zstd_level: a learner asks for the absolute through zstd; it unwraps what
            # it gets under the bound of the fragment (trunk_syncer/learner.py: _decode_absolute)
            md.append(("x-mesh-trunk-accept-zstd", "1"))
        md.extend(self._sealed_read_md(what, request))      # sealed content keys only; else nothing
        kw: dict[str, Any] = {"metadata": md} if md else {}
        if policy is not None:
            stall, progress, max_s = policy
            timeout = float(max_s()) if callable(max_s) else float(self.fetch_max_s)
            if not math.isfinite(timeout):
                raise ValueError(f"blob_policy deadline must be finite, got {timeout!r}")
            timeout = max(0.001, timeout)
            call = method(request, timeout=timeout, **kw)
            self._last_stream_call.value = call
            return watched_stream(call, what=what, stall_s=stall, progress=[self.byte_progress, progress])
        stall = self.byte_stall_s
        if stall is None or stall <= 0:
            call = method(request, timeout=self.timeout_s, **kw)
            self._last_stream_call.value = call
            return (self._counted(frame) for frame in call)
        call = method(request, timeout=float(self.fetch_max_s), **kw)
        self._last_stream_call.value = call
        return watched_stream(call, what=what, stall_s=float(stall), progress=self.byte_progress)

    def _counted(self, frame: Any) -> Any:
        self.byte_progress.note(_frame_bytes(frame))
        return frame

    # -- sealed transport_security.content_keys ---------------------------------
    # ``content_keys``: an epoch key ring (content_key_service.EpochKeyRing), set by the learner that owns
    # this transport when the run seals the key. None (every run without it): no header is sent, nothing is
    # opened, and the reads are exactly as before.
    content_keys: Any = None

    def _sealed_read_md(self, what: str, request: Any) -> list[tuple[str, str]]:
        ring = getattr(self, "content_keys", None)
        if ring is not None:
            # a learner: "I take sealed envelopes", with the newest epoch it has seen
            held = ring.epochs()
            return [("x-mesh-trunk-accept-sealed", str(held[-1] if held else 1))]
        home_auth = getattr(self, "_home_auth", None)
        if home_auth is None:
            return []
        from mesh.control import content_keys as _ck
        if not _ck.sealed_required():
            return []
        # a home: its signed statement for this exact read (the relay serves plaintext to proven homes only)
        if what == "poll_records":
            return list(home_auth.rpc_metadata("TrunkFetchVersion", {
                "fragment_id": int(request.fragment_id), "since_version": int(request.since_version)}))
        if what == "fetch_absolute":
            return list(home_auth.rpc_metadata("TrunkFetchAbsolute", {
                "fragment_id": int(request.fragment_id), "version": int(request.version)}))
        return []

    def _sealed_refused_before_read(self) -> None:
        """A learner the validators refused (revoked, not admitted) does not download envelopes it cannot
        open: the refusal is raised by name until its back-off has passed."""
        ring = getattr(self, "content_keys", None)
        text = ring.standing_refusal() if ring is not None else ""
        if text:
            self._record("sealed_refused_before_read")
            self._sealed_log_refusal(text)
            raise TrunkTransportError(f"content_key_refused: {text}")

    def _sealed_log_refusal(self, text: str) -> None:
        """One log line per distinct refusal (not one per read): why this process installs nothing."""
        name = str(text).split(":", 1)[0]
        if getattr(self, "_sealed_refusal_logged", "") != name:
            self._sealed_refusal_logged = name
            logger.error("trunk sealed blobs: CONTENT_KEY_REFUSED nothing is installed: %s", str(text)[:400])

    def _open_sealed(self, kind: str, blob: bytes, *, expect_cid: str, what: str) -> bytes:
        """Open a served envelope with the epoch key it names and, where the signed record names the
        plaintext, check the plaintext's content id against it. Refused by name otherwise."""
        from mesh.control import content_keys as _ck
        from mesh.runtime.backbone.store import BlobStore
        try:
            plain = self.content_keys.open(kind, blob)
        except _ck.ContentKeyError as exc:
            self._record("sealed_blobs_refused")
            self._sealed_log_refusal(str(exc))
            raise TrunkTransportError(f"content_key_refused: {what}: {exc}") from exc
        if expect_cid and BlobStore.cid_of(plain) != str(expect_cid):
            self._record("sealed_blobs_refused")
            raise TrunkTransportError(
                f"content_key_refused: REFUSED_CONTENT_BLOB_RECORD: {what}: the opened blob is not the one the signed record names")
        self._record("sealed_blobs_opened")
        self._record("sealed_bytes_opened", float(len(plain)))
        n = int(self.metrics.get("sealed_blobs_opened", 0))
        if n == 1 or n % 100 == 0:
            # one line at the first envelope and every hundredth: what a reader of this process's log needs to
            # see that it installs from sealed envelopes (counts only)
            logger.warning("trunk sealed blobs: SEALED_ENVELOPES_OPENED n=%d epoch=%d last=%s bytes=%d",
                           n, _ck.blob_epoch(blob), what, int(self.metrics.get("sealed_bytes_opened", 0)))
        return plain

    def _record(self, name: str, value: float = 1.0) -> None:
        with self._metrics_lock:
            self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def wait_run_binding(self, bound_s: float) -> int:
        """For a process at its START (a trunk home): open the channel to each relay this transport dials
        and wait, at most ``bound_s`` in all, until the TLS run binding of every one that could not be
        reached when its channel was made has been verified (``tls.wait_run_binding``: probes with a
        back-off; no request is sent). Returns the number of such probes (0: every relay was checked when
        its channel was made, or the lane has no TLS). A relay that answers with a certificate of another
        run or authority is refused at once; at the bound the wait ends with ``TrunkTransportError``."""
        from . import tls as _tls

        deadline = time.monotonic() + max(0.0, float(bound_s))
        probes = 0
        groups = [self._stubs]
        other = getattr(self, "_commit_stubs", None)
        if other is not None and other is not self._stubs:
            groups.append(other)
        for stubs in groups:
            if stubs._fixed is not None:
                continue
            for endpoint in list(stubs.endpoints):
                address = stubs._address(endpoint)
                try:
                    stubs._stub_for_endpoint(endpoint)
                    with stubs._lock:
                        channel = stubs._channels.get(address)
                    if channel is not None:
                        probes += _tls.wait_run_binding(channel, deadline - time.monotonic())
                except grpc.RpcError as exc:
                    if exc.code() == grpc.StatusCode.UNAVAILABLE:
                        raise TrunkTransportError(
                            f"REFUSED_RELAY_NOT_VERIFIED_AT_START: relay {address} could not be reached for its TLS "
                            f"run binding check within {float(bound_s):.0f} s ({exc.details()}); nothing was sent to it") from None
                    raise TrunkTransportError(f"relay {address}: {exc.details()}") from None
                except TrunkTransportError:
                    raise
                except RuntimeError as exc:
                    if "REFUSED_TLS_RUN_BINDING" not in str(exc):
                        raise
                    raise TrunkTransportError(f"relay {address}: {exc}") from None
        if probes:
            self._record("run_binding_probes_at_start", probes)
        return probes

    def _call(self, fn: Callable[[Any], Any], *, what: str) -> Any:
        """``fn(stub)`` with bounded retries over transport failures; the
        callable must CONSUME any response stream before returning."""
        delay = self.backoff_s
        last: BaseException | None = None
        for attempt in range(self.max_attempts):
            try:
                if self._protocol_unverified:
                    self._skip_unverified()
                return fn(self._stubs.stub())
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                last = exc
                self._record(f"rpc_errors:{what}")
                if code not in _RETRYABLE or attempt == self.max_attempts - 1:
                    raise TrunkTransportError(f"{what}: {th.rpc_status(exc)}") from exc
                logger.warning("trunk transport %s failed (%s), retrying", what, th.rpc_status(exc))
                self._stubs.rotate()
                time.sleep(delay)
                delay = min(self.backoff_max_s, delay * 2)
            except th.TrunkHomeError as exc:
                raise TrunkTransportError(f"{what}: {exc}") from exc
        raise TrunkTransportError(f"{what}: {last!r}")

    # -- wire conversions -------------------------------------------------
    def _to_type(self, name: str, data: Mapping[str, Any]) -> Any:
        cls = getattr(self.wire, name, None) if self.wire is not None else None
        if cls is None:
            return dict(data)
        return th.from_plain(cls, data)

    # -- shared reads -------------------------------------------------------
    def _shard_index(self, fragment_id: int) -> int:
        node = int(getattr(self, "node_id", 0))
        shift = int(getattr(self, "_shard_shift", 0))
        return (node + int(fragment_id) + shift) % max(1, len(self._stubs.endpoints))

    def use_other_relays(self, fragment_id: int | None = None) -> None:
        """Move every read to the next relay (the rotating cursor and the shard of each fragment). Called
        by a learner whose relay named a head term that no signed record showed within the wait."""
        self._shard_shift = int(getattr(self, "_shard_shift", 0)) + 1
        self._stubs.rotate()
        self._record("relays_changed_by_caller")

    def _call_sharded(self, fn: Callable[[Any], Any], *, what: str, fragment_id: int) -> Any:
        """Blob-carrying reads: first the endpoint this (node, fragment)
        shards to (so every relay serves its share of the fan-out), then the
        rotating retry path."""
        served = self.__dict__.setdefault("_served_by", {})
        if self.shard_reads and len(self._stubs.endpoints) > 1 and (
                not self._protocol_unverified or self._endpoint_usable(
                    self._stubs.endpoints[self._shard_index(fragment_id) % len(self._stubs.endpoints)])):
            try:
                idx = self._shard_index(fragment_id)
                if self.__dict__.get("_avoid_until"):
                    # (sealed signed_terms) the shard's relay is one this process avoids: the next one that is not
                    _n = len(self._stubs.endpoints)
                    for _step in range(_n):
                        _ep = self._stubs.endpoints[(idx + _step) % _n]
                        if not self._avoided(_ep) and (not self._protocol_unverified or self._endpoint_usable(_ep)):
                            idx += _step
                            break
                out = fn(self._stubs.stub_at(idx))
                served[int(fragment_id)] = str(self._stubs.endpoints[idx % len(self._stubs.endpoints)])
                return out
            except grpc.RpcError as exc:
                self._record(f"rpc_errors:{what}")
                if (exc.code() if hasattr(exc, "code") else None) not in _RETRYABLE:
                    raise TrunkTransportError(f"{what}: {th.rpc_status(exc)}") from exc
            except th.TrunkHomeError as exc:
                raise TrunkTransportError(f"{what}: {exc}") from exc
        out = self._call(fn, what=what)
        served[int(fragment_id)] = str(getattr(self._stubs, "current", "") or "")
        return out

    def served_by(self, fragment_id: int) -> str:
        """The relay that answered this process's last read of ``fragment_id`` (records, blobs): who to
        name when what it handed out is refused. Empty before the first read."""
        return str(self.__dict__.get("_served_by", {}).get(int(fragment_id), ""))

    def verify_protocol(self, fragment_ids: Sequence[int], *, tolerate_silent_minority: bool = False) -> None:
        """Fence every ingress, including one not selected by head() today.

        Reads/uploads shard across endpoints later, so checking only the first
        healthy relay leaves mixed old/new deployments capable of stripping
        generation metadata. Home identities are checked by each head probe.

        ``tolerate_silent_minority`` (a learner of a run that seals outage.start_relay_majority):
        see ``_verify_protocol_by_majority``. Without it every endpoint must answer, as before.
        """
        if not os.environ.get('MESH_SUCCESSOR_PROFILE'):
            return
        from mesh.runtime.trunk_syncer.successor import expected_config_sha256
        required = expected_config_sha256()   # the profile THIS env names (v2 on a delta host)
        fragment = int(next(iter(fragment_ids)))
        request = pb.TrunkHeadRequest(run_id=self.run_id, fragment_id=fragment,
            protocol_revision=2, successor_config_sha256=required)
        if tolerate_silent_minority:
            self._verify_protocol_by_majority(request, required, fragments=[int(f) for f in fragment_ids])
            return
        for index in range(max(1, len(self._stubs.endpoints))):
            response = self._stubs.stub_at(index).TrunkHead(request, timeout=self.timeout_s)
            if int(response.protocol_revision) == 2 and int(response.term) == 0 and not response.successor_config_sha256:
                raise TrunkHomeNotReady(f'relay ingress {index}: awaiting initial home lease')
            if int(response.protocol_revision) != 2 or str(response.successor_config_sha256) != required:
                raise TrunkProtocolMismatch(f'relay ingress {index}: incompatible trunk protocol/profile')

    # -- sealed outage.start_relay_majority: the check passes with a silent minority ----------------
    # endpoint -> monotonic time of its last probe, for the endpoints that did not answer the start
    # check. None (the class default) on every transport that never ran the majority check.
    _protocol_unverified: dict | None = None
    _protocol_probe: tuple | None = None

    @staticmethod
    def _judge_protocol_answer(index: int, response, required: str) -> None:
        if int(response.protocol_revision) == 2 and int(response.term) == 0 and not response.successor_config_sha256:
            raise TrunkHomeNotReady(f'relay ingress {index}: awaiting initial home lease')
        if int(response.protocol_revision) != 2 or str(response.successor_config_sha256) != required:
            raise TrunkProtocolMismatch(f'relay ingress {index}: incompatible trunk protocol/profile')

    # True on a transport whose start check ran by the majority rule: a head answer marked ``stale``
    # (a relay answering for a fragment whose home relay is silent; it carries no profile identity) is
    # then not judged for the profile and is never returned as fresh. False: every answer is judged.
    _stale_answers_unjudged = False

    def _head_call_extra(self) -> dict:
        """Keyword arguments for a ``TrunkHead`` call: on a transport whose start check ran by the majority
        rule, the metadata by which a relay of a run that seals the rule is asked for a stale answer
        instead of a failure when a fragment's home relay is silent. Nothing on every other transport."""
        if not self._stale_answers_unjudged:
            return {}
        return {"metadata": ((th.TrunkHome.STALE_HEAD_OK_METADATA, "1"),)}

    def _verify_protocol_by_majority(self, request, required: str, *, fragments: Sequence[int] = ()) -> None:
        """Every endpoint is asked at once, each with a short bound. An endpoint that ANSWERS is judged
        exactly as the plain check judges it (not ready, or another protocol: the start ends). An
        endpoint that does not answer (UNAVAILABLE or DEADLINE_EXCEEDED) is silent. With a silent
        endpoint the check passes only when a strict majority of all endpoints passed; the silent ones
        are named in one warning line, the read cursor moves to an endpoint that passed, and a silent
        endpoint is used again only after it has passed the same check (``_endpoint_usable``)."""
        endpoints = list(self._stubs.endpoints)
        n = max(1, len(endpoints))
        bound = max(.01, min(float(self.timeout_s), PROTOCOL_CHECK_SILENT_BOUND_S))

        self._stale_answers_unjudged = True
        # An endpoint that answers ``stale`` for the probed fragment (that fragment's home sits behind a
        # relay that does not answer) says nothing about the protocol: it is asked for the next fragment,
        # inside the same bound. One that has a fresh answer for no fragment has not passed.
        others = [f for f in dict.fromkeys(int(f) for f in fragments) if f != int(request.fragment_id)]

        def ask(index: int):
            end = time.monotonic() + bound
            answer = None
            for fragment in (int(request.fragment_id), *others):
                left = end - time.monotonic()
                if left <= 0:
                    break
                probe = request if fragment == int(request.fragment_id) else pb.TrunkHeadRequest(
                    run_id=request.run_id, fragment_id=fragment, protocol_revision=request.protocol_revision,
                    successor_config_sha256=request.successor_config_sha256)
                try:
                    answer = self._stubs.stub_at(index).TrunkHead(probe, timeout=max(.01, left),
                                                                  **self._head_call_extra())
                except grpc.RpcError as exc:
                    return exc
                if not bool(answer.stale):
                    return answer
            return _OnlyStaleAnswers()

        if n == 1:
            answers = [ask(0)]
        else:
            with ThreadPoolExecutor(max_workers=min(n, 16), thread_name_prefix="trunk-protocol-check") as pool:
                answers = list(pool.map(ask, range(n)))
        silent: list[int] = []
        passed: list[int] = []
        for index, answer in enumerate(answers):
            if isinstance(answer, _OnlyStaleAnswers):
                silent.append(index)
                continue
            if isinstance(answer, grpc.RpcError):
                code = answer.code() if hasattr(answer, "code") else None
                if code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                    silent.append(index)
                    continue
                raise answer
            self._judge_protocol_answer(index, answer, required)
            passed.append(index)
        if not silent:
            return
        if len(passed) * 2 <= n:
            logger.warning("TRUNK_PROTOCOL_CHECK_REFUSED passed=%d of %d endpoints, %d did not answer: %s",
                           len(passed), n, len(silent), ", ".join(endpoints[i] for i in silent if i < len(endpoints)))
            first = answers[silent[0]]
            if isinstance(first, _OnlyStaleAnswers):
                raise TrunkTransportError("protocol check: no endpoint majority has a fresh head of any fragment")
            raise first
        now = time.monotonic()
        self._protocol_probe = (request, required)
        self._protocol_unverified = {endpoints[i]: now for i in silent if i < len(endpoints)}
        with self._stubs._lock:
            self._stubs._index = passed[0]
        self._record("protocol_check_silent_endpoints", float(len(silent)))
        logger.warning(
            "TRUNK_PROTOCOL_CHECK_SILENT_MINORITY passed=%d of %d endpoints; not answering, left out until "
            "they pass the check: %s", len(passed), n, ", ".join(sorted(self._protocol_unverified)))

    def _endpoint_usable(self, endpoint: str) -> bool:
        """False for an endpoint that did not answer the start check and has not passed it since. Such an
        endpoint is probed again at most every ``PROTOCOL_RECHECK_EVERY_S`` with a short bound: when it
        passes it is used again (one line), when it answers with another protocol the same error as at
        start is raised. True at once on a transport with no such endpoint."""
        pending = self._protocol_unverified
        if not pending or endpoint not in pending:
            return True
        now = time.monotonic()
        if now - float(pending.get(endpoint, now)) < PROTOCOL_RECHECK_EVERY_S:
            return False
        pending[endpoint] = now          # one prober at a time, and the next probe no sooner
        request, required = self._protocol_probe
        try:
            response = self._stubs._stub_for_endpoint(endpoint).TrunkHead(
                request, timeout=max(.01, min(float(self.timeout_s), PROTOCOL_RECHECK_BOUND_S)),
                **self._head_call_extra())
        except grpc.RpcError:
            return False
        if bool(response.stale):
            return False                 # it answered, but cannot vouch for the probed fragment's home yet
        try:
            self._judge_protocol_answer(self._stubs.endpoints.index(endpoint)
                                        if endpoint in self._stubs.endpoints else -1, response, required)
        except TrunkHomeNotReady:
            return False
        pending.pop(endpoint, None)
        self._record("protocol_check_endpoints_back")
        logger.warning("TRUNK_PROTOCOL_CHECK_ENDPOINT_BACK %s passed the check and is used again", endpoint)
        return True

    def _skip_unverified(self) -> None:
        """Move the rotating cursor past endpoints that have not passed the start check."""
        if not self._protocol_unverified:
            return
        for _ in range(max(1, len(self._stubs.endpoints))):
            if self._endpoint_usable(self._stubs.current):
                return
            self._stubs.rotate()

    def wait_for_protocol(self, fragment_ids: Sequence[int], *, timeout_s: float = 1200.0,
                          poll_s: float = 2.0) -> None:
        """Noncollective startup wait: genesis is exported before this call.

        Every GPU rank waits independently, so no rank holds an NCCL collective
        while the homes are booting. An active incompatible home/old relay is a
        fatal error; only a new empty home or connectivity failure is retried.
        """
        deadline = time.monotonic() + float(timeout_s)
        original_timeout = self.timeout_s
        last = None
        try:
            while time.monotonic() < deadline:
                self.timeout_s = min(original_timeout, 5.0, max(.01, deadline - time.monotonic()))
                try:
                    self.verify_protocol(fragment_ids)
                    for fragment in fragment_ids:
                        self.head(int(fragment))
                    return
                except (TrunkHomeNotReady, TrunkTransportError, grpc.RpcError) as exc:
                    last = exc
                    time.sleep(min(float(poll_s), max(0.0, deadline - time.monotonic())))
            raise TrunkTransportError(f'home startup handshake timed out: {last}')
        finally:
            self.timeout_s = original_timeout

    def head_info(self, fragment_id: int) -> dict:
        """``{known, version, digest, term, retain_until, home, is_home,
        sealed, stale, authoritative_version, synced_age_s, endpoint}`` for
        the fragment. A ``stale`` mirror answer is retried on the other
        endpoints; the freshest answer wins (highest authoritative version,
        fresh before stale)."""
        return self._head_info(fragment_id)

    def _head_info(self, fragment_id: int, *, allow_initial_home: bool = False) -> dict:
        from mesh.runtime.trunk_syncer.successor import expected_config_sha256
        required = expected_config_sha256() if os.environ.get('MESH_SUCCESSOR_PROFILE') else ''
        request = pb.TrunkHeadRequest(run_id=self.run_id, fragment_id=int(fragment_id),
                                     protocol_revision=2 if required else 0,
                                     successor_config_sha256=required)
        n = max(1, len(self._stubs.endpoints))
        best: dict | None = None
        errors: list[str] = []
        for i in self._head_order(n):
            endpoint = self._stubs.endpoints[(self._stubs._index + i) % n] if self._stubs.endpoints else "<stub>"
            if self._protocol_unverified and not self._endpoint_usable(endpoint):
                errors.append(f"{endpoint}: has not answered the protocol check")
                continue
            try:
                if self.terms_granted():
                    # the grant of the head's term rides in the trailer (sealed signed_terms)
                    resp, _call = self._stubs.stub_at(self._stubs._index + i).TrunkHead.with_call(
                        request, timeout=self.timeout_s, **self._head_call_extra())
                    self._take_head_grants(_call, endpoint)
                else:
                    resp = self._stubs.stub_at(self._stubs._index + i).TrunkHead(
                        request, timeout=self.timeout_s, **self._head_call_extra())
            except grpc.RpcError as exc:
                errors.append(f"{endpoint}: {th.rpc_status(exc)}")
                self._record("rpc_errors:head")
                continue
            initial_home = (int(resp.protocol_revision) == 2 and int(resp.term) == 0
                            and not resp.successor_config_sha256)
            unjudged = self._stale_answers_unjudged and bool(resp.stale)
            if required and initial_home and not allow_initial_home and not unjudged:
                raise TrunkHomeNotReady(f'fragment {fragment_id}: awaiting initial home lease')
            if required and not unjudged and not (allow_initial_home and initial_home) and (
                    int(resp.protocol_revision) != 2 or str(resp.successor_config_sha256) != required):
                raise TrunkProtocolMismatch(
                    f'fragment {fragment_id}: active home protocol/profile mismatch '
                    f'(revision={resp.protocol_revision}, config={resp.successor_config_sha256!r}); '
                    'deploy matching boxes, relays and syncer homes before training')
            info = {
                "known": bool(resp.known), "version": int(resp.version), "digest": str(resp.digest),
                "term": int(resp.term), "retain_until": int(resp.retain_until), "home": str(resp.home),
                "is_home": bool(resp.is_home), "sealed": bool(resp.sealed), "stale": bool(resp.stale),
                "authoritative_version": int(resp.authoritative_version or resp.version),
                "synced_age_s": float(resp.synced_age_s), "endpoint": endpoint,
            }
            if not info["stale"]:
                return info
            self._record("head_stale_answers")
            if best is None or info["authoritative_version"] > best["authoritative_version"]:
                best = info
        if best is not None:
            return best
        raise TrunkTransportError("head: " + ("; ".join(errors) if errors else "no endpoint"))

    def home_term(self, fragment_id: int) -> int:
        """The term the fragment's HOME answers with (its lease term when it is above the head's): every
        relay is asked and only an answer that says ``is_home`` counts, because a mirror answers with the
        term of the last record it holds. 0 when no home answered."""
        from mesh.runtime.trunk_syncer.successor import expected_config_sha256
        required = expected_config_sha256() if os.environ.get('MESH_SUCCESSOR_PROFILE') else ''
        request = pb.TrunkHeadRequest(run_id=self.run_id, fragment_id=int(fragment_id),
                                     protocol_revision=2 if required else 0, successor_config_sha256=required)
        best = 0
        for i in range(max(1, len(self._stubs.endpoints))):
            if self._protocol_unverified and not self._endpoint_usable(
                    self._stubs.endpoints[i % len(self._stubs.endpoints)]):
                continue                 # it has not passed the start check: its word on the term is not taken
            try:
                resp = self._stubs.stub_at(i).TrunkHead(request, timeout=min(self.timeout_s, 5.0))
            except grpc.RpcError:
                continue
            if bool(resp.is_home):
                best = max(best, int(resp.term))
        return best

    def head(self, fragment_id: int) -> HeadTuple:
        """``(version, digest)`` with ``.known`` (False = nothing published
        yet; ``digest`` is then the registered genesis digest or ""),
        ``.sealed``, ``.term``."""
        return HeadTuple(self.head_info(fragment_id))

    def batch_heads(self, fragment_ids: Sequence[int]) -> dict[int, HeadTuple]:
        """Fetch heads for many fragments in ONE ``TrunkBatchHead`` RPC (closes limit 7.5).

        Falls back transparently to per-fragment ``head()`` if the relay returns
        ``UNIMPLEMENTED`` (older relay compatibility)."""
        fids = [int(f) for f in fragment_ids]
        if not fids:
            return {}
        if getattr(self, "_batch_head_unsupported", False):
            return {f: self.head(f) for f in fids}
        from mesh.runtime.trunk_syncer.successor import expected_config_sha256
        required = expected_config_sha256() if os.environ.get('MESH_SUCCESSOR_PROFILE') else ''
        request = pb.TrunkBatchHeadRequest(
            run_id=self.run_id,
            fragment_ids=fids,
            protocol_revision=2 if required else 0,
            successor_config_sha256=required,
        )
        n = max(1, len(self._stubs.endpoints))
        errors: list[str] = []
        for i in self._head_order(n):
            endpoint = self._stubs.endpoints[(self._stubs._index + i) % n] if self._stubs.endpoints else "<stub>"
            if self._protocol_unverified and not self._endpoint_usable(endpoint):
                errors.append(f"{endpoint}: has not answered the protocol check")
                continue
            try:
                if self.terms_granted():
                    resp, _call = self._stubs.stub_at(self._stubs._index + i).TrunkBatchHead.with_call(
                        request, timeout=self.timeout_s)
                    self._take_head_grants(_call, endpoint)
                else:
                    resp = self._stubs.stub_at(self._stubs._index + i).TrunkBatchHead(request, timeout=self.timeout_s)
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                if code == grpc.StatusCode.UNIMPLEMENTED:
                    self._batch_head_unsupported = True
                    return {f: self.head(f) for f in fids}
                errors.append(f"{endpoint}: {th.rpc_status(exc)}")
                self._record("rpc_errors:batch_heads")
                continue
            out: dict[int, HeadTuple] = {}
            for entry in resp.entries:
                r = entry.head
                fid = int(entry.fragment_id)
                initial_home = (int(r.protocol_revision) == 2 and int(r.term) == 0 and not r.successor_config_sha256)
                if required and initial_home:
                    raise TrunkHomeNotReady(f'fragment {fid}: awaiting initial home lease')
                if required and (int(r.protocol_revision) != 2 or str(r.successor_config_sha256) != required):
                    raise TrunkProtocolMismatch(
                        f'fragment {fid}: active home protocol/profile mismatch '
                        f'(revision={r.protocol_revision}, config={r.successor_config_sha256!r})'
                    )
                out[fid] = HeadTuple({
                    "known": bool(r.known), "version": int(r.version), "digest": str(r.digest),
                    "term": int(r.term), "retain_until": int(r.retain_until), "home": str(r.home),
                    "is_home": bool(r.is_home), "sealed": bool(r.sealed), "stale": bool(r.stale),
                    "authoritative_version": int(r.authoritative_version or r.version),
                    "synced_age_s": float(r.synced_age_s), "endpoint": endpoint,
                })
            self._record("batch_heads_calls")
            return out
        raise TrunkTransportError("batch_heads: " + ("; ".join(errors) if errors else "no endpoint"))

    def capture_policy_record(self, fragment_id: int, version: int):
        """Read committed capture metadata even when its update blob expired."""
        if self.record_terms_verified():
            # Record signatures in use: this record decides a hydrating learner's capture policy and the
            # fate of the offer it dropped, so it passes the same proof check as every polled record.
            page, _stopped = self._poll_records_page(
                int(fragment_id), int(version) - 1, max_records=1, include_blobs=False)
            for record, _blob in page:
                if int(record.version) == int(version):
                    return record
            raise TrunkTransportError(f'capture policy record unavailable: {fragment_id}@{version}')
        records, _head = self._call_sharded(
            lambda stub: th.parse_version_stream(stub.TrunkFetchVersion(
                pb.TrunkVersionRequest(run_id=self.run_id, fragment_id=int(fragment_id),
                    since_version=int(version) - 1, max_records=1, include_blobs=False),
                timeout=self.timeout_s)),
            what='capture_policy', fragment_id=int(fragment_id),
        )
        for item in records:
            data = item.get('record', item) if isinstance(item, Mapping) else item[0]
            record = self._to_type('VersionRecord', data)
            if int(record.version) == int(version):
                return record
        raise TrunkTransportError(f'capture policy record unavailable: {fragment_id}@{version}')

    def _poll_records_page(
        self, fragment_id: int, since_version: int, *, max_records: int,
        include_blobs: bool,
    ) -> tuple[list[tuple[Any, bytes | None]], bool]:
        """Fetch and verify one bounded page of committed VersionRecords."""
        if include_blobs and getattr(self, "content_keys", None) is not None:
            self._sealed_refused_before_read()
        records, head = self._call_sharded(
            lambda stub: th.parse_version_stream(self._blob_stream(
                stub.TrunkFetchVersion,
                pb.TrunkVersionRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id),
                    since_version=int(since_version), max_records=int(max_records),
                    include_blobs=bool(include_blobs),
                ),
                what="poll_records",
            )),
            what="poll_records", fragment_id=int(fragment_id),
        )
        proofs_by_key: dict[str, Any] = {}
        stream_call = getattr(self._last_stream_call, "value", None)
        if stream_call is not None and hasattr(stream_call, "trailing_metadata"):
            from mesh.runtime.backbone.trunk_auth import RECORD_PROOFS_TRAILER
            for mk, mv in (stream_call.trailing_metadata() or ()):
                if str(mk).lower() == RECORD_PROOFS_TRAILER:
                    proofs_by_key = json.loads(str(mv))
                    break
        if proofs_by_key:
            with self._metrics_lock:
                self._record_proofs.update(proofs_by_key)
        if head.get("stale"):
            self._record("poll_stale_answers")
        self._last_head = head
        # this thread's own copy of the page's head: poll_records reads it to tell a page the relay cut
        # short from the last one (``_last_head`` is shared by every polling thread)
        self._last_stream_call.head = head
        if not hasattr(self, "last_record_proofs") or self.last_record_proofs is None:
            self.last_record_proofs: dict[str, Any] = {}
        if proofs_by_key:
            if isinstance(proofs_by_key, Mapping) and "grants" in proofs_by_key:
                # sealed signed_terms: a page says each grant once; kept here with every proof given its
                # grant back, so that whoever collects the proofs of many pages holds each record's grant
                from mesh.runtime.backbone.trunk_auth import proofs_with_grants as _with_grants
                self.last_record_proofs.update(_with_grants(proofs_by_key))
            else:
                self.last_record_proofs.update(proofs_by_key)
        out: list[tuple[Any, bytes | None]] = []
        stopped_on_blob = False
        for item in records:
            if include_blobs and item["kind"] == th.UPDATE and item["blob"] is None:
                self._record("blob_unavailable")
                stopped_on_blob = True
                break
            rec_d = item["record"]
            # The one place a record from a relay enters this process (learner poll, hydrate and
            # capture policy; home replay above a checkpoint, replay from genesis, adoption): with
            # registered home keys the auth object ends in trunk_auth.verify_relayed_record.
            if self._auth is not None and hasattr(self._auth, "verify_record_proof"):
                from mesh.runtime.backbone.trunk_auth import TrunkAuthError
                # the whole record goes to the check when the signature covers it (term included)
                whole = {"record": rec_d} if self.record_terms_verified() else {}
                try:
                    self._auth.verify_record_proof(
                        run_epoch=int(rec_d["run_epoch"]),
                        fragment_id=int(rec_d["fragment_id"]),
                        version=int(rec_d["version"]),
                        prev_digest=str(rec_d["prev_digest"]),
                        digest=str(rec_d["digest"]),
                        blob_cid=str(rec_d.get("blob_cid", "")),
                        kind=str(rec_d["kind"]),
                        proofs_by_key=proofs_by_key,
                        **whole,
                    )
                except TrunkAuthError as exc:
                    self._record("record_auth_rejected")
                    if self.terms_granted() and "is not granted to the home that signed it" in str(exc):
                        # Sealed signed_terms: the relay handed out a record whose term the validators did
                        # not grant to its signer (no grant with it, or one they did not sign). Said by the
                        # relay's name, and the reads leave that relay: the fragment is read elsewhere.
                        _ep = self.served_by(int(rec_d["fragment_id"]))
                        self.avoid_relay(_ep)
                        if self.note_term_refusal(_ep, int(rec_d["fragment_id"]), "record_term_not_granted", str(exc)):
                            self._stubs.rotate()
                    raise TrunkTransportError(f"auth_rejected: {exc}") from exc
                if whole:
                    self._record("records_verified")
            if self._receipt_log_dir:
                rk = (int(rec_d["fragment_id"]), int(rec_d["version"]))
                if rk not in self._version_receipts_logged:
                    self._version_receipts_logged.add(rk)
                    pkey = f"{rk[0]}:{rk[1]}"
                    vrcpt = self._sign_version_receipt(rec_d, proofs_by_key.get(pkey))
                    if vrcpt is not None:
                        self._append_receipt_record(vrcpt)
            if item["blob"] is not None and getattr(self, "content_keys", None) is not None:
                # sealed content keys: what arrived is the envelope (verified above against the id the relay
                # named for it); open it, then hold the plaintext to the content id in the SIGNED record
                item = dict(item, blob=self._open_sealed(
                    "trunk-version", item["blob"], expect_cid=str(rec_d.get("blob_cid", "")),
                    what=f"fragment {int(rec_d['fragment_id'])} version {int(rec_d['version'])}"))
            out.append((self._to_type("VersionRecord", item["record"]), item["blob"]))
        return out, stopped_on_blob

    def poll_records(
        self, fragment_id: int, since_version: int, *, max_records: int = 0,
        include_blobs: bool = True,
    ) -> list[tuple[Any, bytes | None]]:
        """Committed records with version > since_version and their blobs
        (None for a NOOP or when ``include_blobs=False``). Paginates safely so
        per-RPC ``x-mesh-trunk-record-proofs`` trailing metadata stays below
        gRPC's 8 KiB soft / 16 KiB hard header limit even across hundreds of
        versions. When ``include_blobs`` is True, stops BEFORE an UPDATE whose
        blob the relay no longer holds (KEEP_BLOBS)."""
        raw_cap = os.environ.get("MESH_TRUNK_FETCH_MAX_RECORDS_PER_PAGE", "24").strip()
        try:
            page_cap = int(raw_cap)
        except ValueError:
            page_cap = 24
        if self.record_terms_verified():
            # proofs carry two signatures now: fewer records keep one page's trailer under the limit
            from mesh.runtime.backbone.trunk_auth import RECORD_PROOF_PAGE_MAX, RECORD_PROOF_PAGE_MAX_WITH_GRANTS
            # (with term grants a relay serves fewer per page: ask for what it serves, or a page that
            #  comes back full would be taken for the last one)
            _cap = (RECORD_PROOF_PAGE_MAX_WITH_GRANTS if getattr(getattr(self, "_auth", None), "term_grants", None) is not None
                    else RECORD_PROOF_PAGE_MAX)
            page_cap = _cap if page_cap <= 0 else min(page_cap, _cap)
        if page_cap <= 0:
            out, _ = self._poll_records_page(
                fragment_id, since_version, max_records=int(max_records),
                include_blobs=include_blobs,
            )
            self._record("records_polled", float(len(out)))
            return out

        want = int(max_records)
        cur_since = int(since_version)
        all_out: list[tuple[Any, bytes | None]] = []
        while True:
            if want > 0:
                rem = want - len(all_out)
                if rem <= 0:
                    break
                req_limit = min(rem, page_cap)
            else:
                req_limit = page_cap
            page, stopped_on_blob = self._poll_records_page(
                fragment_id, cur_since, max_records=req_limit,
                include_blobs=include_blobs,
            )
            if not page:
                break
            all_out.extend(page)
            last_v = int(page[-1][0].version)
            if stopped_on_blob or last_v <= cur_since:
                break
            if len(page) < req_limit:
                # A page shorter than asked for is the last one only when the relay's head, sent with
                # the page, is not above it. A relay may serve fewer records per page than this client
                # asks for (its own cap follows what IT holds: registered home keys, term grants, its
                # environment); taking such a page for the end silently drops every later record.
                try:
                    head_v = int((getattr(self._last_stream_call, "head", None) or {}).get("version"))
                except (TypeError, ValueError):
                    head_v = None
                if head_v is None or last_v >= head_v:
                    break
                self._record("poll_pages_cut_short_by_relay")
            cur_since = last_v
        self._record("records_polled", float(len(all_out)))
        return all_out

    def poll_next_record(self, fragment_id: int, since_version: int):
        """Steady installs consume one version; hydrate still fetches a suffix."""
        return self.poll_records(fragment_id, since_version, max_records=1)

    def poll_partition(self, fragment_id: int) -> int:
        """Scheduling lane: a failed relay must not occupy every poll worker."""
        return self._shard_index(fragment_id) if self.shard_reads else 0

    def fetch_absolute_meta(self, fragment_id: int, version: int) -> dict | None:
        """Metadata-only query for the newest absolute at or below ``version`` (-1 = newest).

        Returns ``{"fragment_id", "version", "digest", "cid", "term", "nbytes", "url"}`` or None.
        Transfers no payload bytes so a local verified published blob cache can hit by ``cid``.
        """
        meta, _ = self._call_sharded(
            lambda stub: th.parse_absolute_stream(self._blob_stream(
                stub.TrunkFetchAbsolute,
                pb.TrunkAbsoluteRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id), version=int(version),
                    metadata_only=True,
                ),
                what="fetch_absolute_meta",
            )),
            what="fetch_absolute_meta", fragment_id=int(fragment_id),
        )
        return meta

    def fetch_absolute(self, fragment_id: int, version: int) -> tuple[int, bytes]:
        """(version, bf16 absolute bytes): the newest absolute at or below
        ``version`` (-1 = newest). TrunkTransportError when none exists."""
        if getattr(self, "content_keys", None) is not None:
            self._sealed_refused_before_read()
        meta, blob = self._call_sharded(
            lambda stub: th.parse_absolute_stream(self._blob_stream(
                stub.TrunkFetchAbsolute,
                pb.TrunkAbsoluteRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id), version=int(version),
                    metadata_only=False,
                ),
                what="fetch_absolute",
            )),
            what="fetch_absolute", fragment_id=int(fragment_id),
        )
        if meta is None or blob is None:
            self._record("absolute_missing")
            raise TrunkTransportError(f"no absolute for fragment {fragment_id} at or below {version}")
        self._record("absolutes_fetched")
        self._record("absolute_bytes", float(len(blob)))
        if getattr(self, "content_keys", None) is not None:
            # sealed content keys: the envelope is opened here; what is inside (the absolute, or its zstd
            # container) is unwrapped, read and held to the signed state digest by the learner, as always
            blob = self._open_sealed("trunk-absolute", blob, expect_cid="", what=f"absolute of fragment {int(fragment_id)}")
        return int(meta["version"]), blob

    def close(self) -> None:
        self._stubs.close()


# --------------------------------------------------------------------------
# box side
# --------------------------------------------------------------------------

class RelayLearnerTransport(_Base):
    """``LearnerTransport`` over the relay RPCs (module docstring)."""

    # frames are uploaded as built unless a sealed coding is set (a transport built without __init__ has none)
    offer_coding: str = ""

    def __init__(
        self, endpoints: Sequence[str] | None, *, run_id: str, node_id: int = 0, wire: Any = None,
        stub: Any = None, max_pending: int = 64, max_attempts: int = 6, backoff_s: float = 0.5,
        backoff_max_s: float = 30.0, timeout_s: float = 120.0, start: bool = True,
        blocking: bool = True, on_refused: Callable[[str, str], None] | None = None,
        shard_reads: bool = True, prefer_local: bool = True, auth: Any = None,
    ) -> None:
        ordered = endpoint_order_for(endpoints or (), node_id, prefer_local=prefer_local) if endpoints else endpoints
        super().__init__(
            ordered, run_id=run_id, wire=wire, stub=stub, timeout_s=timeout_s,
            max_attempts=max_attempts, backoff_s=backoff_s, backoff_max_s=backoff_max_s,
        )
        self._auth = auth
        self.node_id = int(node_id)
        self.shard_reads = bool(shard_reads)
        self.blocking = bool(blocking)
        # Sealed legacy_trunk_home.offer_coding, set by the learner that owns this transport ("" = frames
        # are uploaded as built). "compact1": a canonical lane frame is uploaded in the compact coding
        # of csrc_compact.py; the envelope, its content ids and its signature are over the frame as built.
        self.offer_coding = ""
        self.offer_bytes_as_built = 0
        self.offer_bytes_on_wire = 0
        self.on_refused = on_refused
        self._queue: "queue.Queue" = queue.Queue(maxsize=max(1, int(max_pending)))
        self._stop = threading.Event()
        self._idle = threading.Condition()
        self._inflight = 0
        self.acks: "collections.deque" = collections.deque(maxlen=256)       # (offer_id, reason)
        self.refusals: "collections.deque" = collections.deque(maxlen=256)   # definite refusals
        self._worker = _mesh_threads.Thread(target=self._loop, name="trunk-learner-send", daemon=True)
        if start and not self.blocking:
            self._worker.start()

    # -- LearnerTransport ---------------------------------------------------
    def send(self, env: Any, packets: Mapping[tuple[str, str], bytes]) -> None:
        """Submit one envelope (module docstring). Blocking by default:
        returns once the relay retained it (or already had it: duplicate);
        raises TrunkSendRefused on a definite refusal, TrunkTransportError
        when the outcome is uncertain."""
        plain = th.check_envelope(env)
        pkts = [(str(c), str(k), bytes(packets[(c, k)])) for c, k in sorted(packets)]
        if self.blocking:
            self._submit(plain, pkts, raise_outcome=True)
            return
        with self._idle:
            self._inflight += 1
        try:
            self._queue.put_nowait((plain, pkts))
        except queue.Full:
            with self._idle:
                self._inflight -= 1
                self._idle.notify_all()
            self._record("send_dropped")
            logger.warning(
                "trunk learner transport: send queue full, dropping offer %s (late on the box)",
                plain["offer_id"],
            )
            return
        self._record("send_queued")

    def flush(self, timeout_s: float = 30.0) -> bool:
        """Block until every queued send was acked or gave up (tests)."""
        deadline = time.monotonic() + float(timeout_s)
        with self._idle:
            while self._inflight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(timeout=remaining)
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._submit(*item, raise_outcome=False)
            except Exception:  # noqa: BLE001 - the worker never dies
                logger.exception("trunk learner transport: send failed")
                self._record("send_failed")
            finally:
                with self._idle:
                    self._inflight -= 1
                    self._idle.notify_all()

    def _refused(self, offer_id: str, reason: str, ack: Mapping[str, Any], *, raise_outcome: bool) -> None:
        self._record(f"send_refused:{reason}")
        self.refusals.append((offer_id, reason))
        logger.warning("trunk learner transport: offer %s refused: %s", offer_id, reason)
        if self.on_refused is not None:
            try:
                self.on_refused(offer_id, reason)
            except Exception:  # noqa: BLE001 - a callback never breaks the send path
                logger.exception("trunk learner transport: on_refused callback failed")
        if raise_outcome:
            raise TrunkSendRefused(reason, ack)

    def _wire_packets(self, packets: list[tuple[str, str, bytes]]) -> list[tuple[str, str, bytes]]:
        """What is uploaded for ``packets``: the same list unless ``offer_coding`` is sealed, then each
        frame in the compact coding when it has one that is smaller."""
        built = sum(len(b) for _c, _k, b in packets)
        if self.offer_coding != "compact1":
            return packets
        from mesh.runtime.backbone import csrc_compact

        out = []
        for cls_name, kind, data in packets:
            coded = csrc_compact.compact(data, level=1)
            out.append((cls_name, kind, data if coded is None else coded))
            self._record("send_frames_compact" if coded is not None else "send_frames_as_built")
        sent = sum(len(b) for _c, _k, b in out)
        self.offer_bytes_as_built += built
        self.offer_bytes_on_wire += sent
        self._record("send_bytes_as_built", float(built))
        self._record("send_bytes_on_wire", float(sent))
        return out

    def _submit(self, env: Mapping[str, Any], packets: list[tuple[str, str, bytes]], *, raise_outcome: bool) -> None:
        delay = self.backoff_s
        offer_id = str(env["offer_id"])
        last = "no attempt"
        wire_packets = self._wire_packets(packets)
        for attempt in range(self.max_attempts):
            if self._stop.is_set():
                return
            try:
                if self._auth is not None and getattr(self._auth, "open_admission_reader", None) is not None:
                    try:
                        self._auth.ensure_self_admitted(int(env["incarnation"]))
                    except Exception as exc:
                        self._refused(offer_id, f"self_admission:{exc}", {}, raise_outcome=raise_outcome)
                        return
                md = None
                if self._auth is not None:
                    # under the compact coding the author also signs the frames as uploaded
                    md = (self._auth.submit_metadata(env, packets, wire_packets=wire_packets)
                          if wire_packets is not packets else self._auth.submit_metadata(env, packets))
                if self._protocol_unverified:
                    self._skip_unverified()
                ack = self._stubs.stub().TrunkSubmitEnvelope(
                    th.envelope_frames(self.run_id, env, wire_packets), timeout=self.timeout_s,
                    **({"metadata": md} if md else {}),
                )
            except grpc.RpcError as exc:
                self._record("send_rpc_errors")
                last = th.rpc_status(exc)
                code = exc.code() if hasattr(exc, "code") else None
                if code not in _RETRYABLE:
                    # A non-retryable transport status is NOT a relay verdict:
                    # uncertain, never a refusal.
                    self.acks.append((offer_id, f"rpc:{last}"))
                    self._record("send_failed")
                    if raise_outcome:
                        raise TrunkTransportError(f"send {offer_id}: {last}") from exc
                    return
                ack = None
            if ack is not None:
                reason = str(ack.reason)
                self.acks.append((offer_id, reason))
                if ack.accepted:
                    self._record("send_duplicate" if ack.duplicate else "send_accepted")
                    if self._receipt_log_dir and not ack.duplicate:
                        node_auth_raw = ""
                        for mk, mv in (md or ()):
                            if str(mk).lower() == "x-mesh-trunk-node-auth":
                                node_auth_raw = str(mv)
                                break
                        self._append_receipt_record({
                            "type": "offer_ack",
                            "run_id": str(self.run_id),
                            "offer_id": offer_id,
                            "fragment_id": int(env["fragment_id"]),
                            "version": int(env["version"]),
                            "node_id": int(env["node_id"]),
                            "incarnation": int(env["incarnation"]),
                            "seq": int(ack.seq),
                            "home": str(ack.home),
                            "ts_ms": int(time.time_ns() // 1_000_000),
                            "node_auth_json": node_auth_raw,
                        })
                    return
                if reason in TERMINAL_SEND_REASONS or reason.startswith("auth_rejected"):
                    self._refused(offer_id, reason, {
                        "accepted": False, "reason": reason, "seq": int(ack.seq), "home": str(ack.home),
                    }, raise_outcome=raise_outcome)
                    return
                last = reason
                self._record("send_retryable_refusals")
            if attempt == self.max_attempts - 1:
                break
            self._stubs.rotate()
            self._stop.wait(delay)
            delay = min(self.backoff_max_s, delay * 2)
        self._record("send_failed")
        logger.warning("trunk learner transport: offer %s gave up after %d attempts (%s)", offer_id, self.max_attempts, last)
        if raise_outcome:
            raise TrunkTransportError(f"send {offer_id}: no acknowledgement after {self.max_attempts} attempts ({last})")

    def close(self) -> None:
        self._stop.set()
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)
        super().close()


# --------------------------------------------------------------------------
# syncer side
# --------------------------------------------------------------------------

class RelaySyncerTransport(_Base):
    """``SyncerTransport`` over the relay RPCs (module docstring). The
    syncer dials the relay on its host; the relay forwards to the home when
    the syncer is mislaunched off it."""

    atomic_publish = True  # relay durably performs blob -> record -> head under one fragment lock

    def __init__(
        self, endpoints: Sequence[str] | None, *, run_id: str, holder_id: int, wire: Any = None,
        stub: Any = None, timeout_s: float = 120.0, checkpoint_timeout_s: float = 600.0,
        lease_ttl_s: float = 0.0, max_attempts: int = 3, backoff_s: float = 0.5,
        backoff_max_s: float = 30.0, auto_renew: bool = False,
        on_lease_change: Callable[[Any], None] | None = None, envelope_pull_workers: int = 3,
        auth: Any = None, commit_dedicated_channel: bool | None = None,
        home_pubkeys: Mapping[Any, Any] | None = None,
    ) -> None:
        super().__init__(
            endpoints, run_id=run_id, wire=wire, stub=stub, timeout_s=timeout_s,
            max_attempts=max_attempts, backoff_s=backoff_s, backoff_max_s=backoff_max_s,
        )
        if commit_dedicated_channel is None:
            commit_dedicated_channel = str(
                os.environ.get("MESH_TRUNK_COMMIT_DEDICATED_CHANNEL", "0") or "0"
            ).strip().lower() in ("1", "true", "yes", "on")
        self._commit_dedicated = bool(commit_dedicated_channel) and (stub is None) and bool(endpoints)
        self._commit_stubs = _Stubs(endpoints, stub=None) if self._commit_dedicated else self._stubs
        self.holder_id = int(holder_id)
        if auth is None:
            from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
            auth = HomeTrunkAuth.from_env(run_id=self.run_id, holder_id=self.holder_id)
        self._home_auth = auth
        # Whose checkpoints this home loads from a relay. With a home key (or
        # a registered key set) every checkpoint read back is verified against
        # these keys before anything is done with it: there is no switch.
        # ``home_pubkeys`` is the run's registered set (holder id -> key, the
        # sealed ``legacy_trunk_home.home_pubkeys``); without it a home with a
        # key trusts its own key only, so it loads what it wrote itself and
        # refuses another home's checkpoint. None = no trunk signatures at
        # all (the legacy default): checkpoints are loaded as before.
        self._checkpoint_keys: dict[int, bytes] | None = None
        if home_pubkeys:
            self._checkpoint_keys = {
                int(h): (bytes.fromhex(k) if isinstance(k, str) else bytes(k)) for h, k in dict(home_pubkeys).items()
            }
        elif auth is not None:
            self._checkpoint_keys = {int(auth.holder_id): bytes(auth.pubkey)}
        # The same keys decide which RECORDS this home takes from a relay: the records above a
        # checkpoint, a replay from genesis and an adoption all read through ``poll_records``, and
        # every record is checked by the function a learner uses (trunk_auth.verify_relayed_record).
        # Without this a relay could append unsigned records to an authentic checkpoint, or withhold
        # the checkpoint and serve a chain of its own from version 1.
        if self._checkpoint_keys is not None:
            from mesh.runtime.backbone.trunk_auth import RecordProofVerifier
            self._auth = RecordProofVerifier(run_id=self.run_id, home_pubkeys=self._checkpoint_keys)
        else:
            # No home key and no registered keys: no trunk signatures at all (the legacy default).
            # Nothing read from a relay can be checked; a public run must not start like this.
            self._record("relay_reads_unverified")
            logger.warning(
                "trunk home transport (run %s, holder %d): NO home key and NO registered home keys: checkpoints "
                "and records read from a relay are NOT verified. Register the home keys "
                "(legacy_trunk_home.home_pubkeys) for any run with relays you do not fully trust",
                self.run_id, self.holder_id)
        self.checkpoint_timeout_s = float(checkpoint_timeout_s)
        self.lease_ttl_s = float(lease_ttl_s)
        self.auto_renew = bool(auto_renew)
        self.on_lease_change = on_lease_change
        if not 1 <= int(envelope_pull_workers) <= 8:
            raise ValueError("envelope_pull_workers must be in [1, 8]")
        self.envelope_pull_workers = int(envelope_pull_workers)  # state application stays serial
        self.live_pull = False     # sealed skip_stale_pull: set by the syncer that owns this transport
        # Sealed offers_stay_compact (set by the home that owns this transport): the relay hands offer
        # frames over in the coding they were uploaded in, and they are expanded HERE, as they are read.
        self.expand_kept_offers = False
        self._kept_frames: "collections.OrderedDict[str, tuple[str, int]]" = collections.OrderedDict()
        self.shard_reads = False              # the syncer talks to its home only
        self.term = 0
        self.token = ""
        self.lease_expires_at = 0.0
        self.lease_lost = False
        self.last_grant: LeaseGrant | None = None
        self._generation = 0
        self._lease_fragments: tuple[int, ...] = ()
        self._genesis: dict[int, str] = {}
        self._leader = False
        self._renew_stop = threading.Event()
        self._renew_thread: threading.Thread | None = None
        self._renew_interval_s = 0.0

    # -- lease --------------------------------------------------------------
    @property
    def is_leader(self) -> bool:
        """The last lease call (or renewal) granted us the home, and it has
        not lapsed by our own clock."""
        return self._leader and time.time() < self.lease_expires_at

    def bootstrap_head_info(self, fragment_id: int) -> dict:
        """Inspect relay state before claiming this home's first lease.

        Only revision-2, term-zero, unconfigured homes bypass the active-profile
        fence. Existing version/digest stay visible to genesis/restore checks.
        Learners and ordinary head reads retain the strict protocol fence.
        """
        return self._head_info(fragment_id, allow_initial_home=True)

    def home_round_periods(self) -> dict:
        if self._protocol_unverified:
            self._skip_unverified()
        response = self._stubs.stub().Health(pb.HealthRequest(), timeout=self.timeout_s)
        prefix = f"trunk_home_period.{self.run_id}."
        out = {}
        for name, value in response.metrics.items():
            if name.startswith(prefix):
                relay, key = name[len(prefix):].rsplit(".", 1)
                out.setdefault(relay, {})[key] = value
        return out

    def register_genesis(self, genesis: Mapping[int, str]) -> None:
        """Genesis digests ({fragment: digest of Pub_p(0)}) to register at
        the home with the next lease call (and every renewal): learners then
        see ``head(p) == (0, genesis)`` with ``known=False`` before the first
        publish and can verify version 0."""
        self._genesis.update({int(f): str(d) for f, d in dict(genesis).items() if str(d)})

    def use_term_grants(self, claimer: Callable[[Sequence[int], int], None]) -> None:
        """``claimer(fragments, term)`` raises unless this home holds the signed grant of ``term``
        (mesh.runtime.trunk_term_grant; set only when the run seals ``signed_terms``)."""
        self._term_claimer = claimer

    def lease(self, fragment_ids: Sequence[int], *, genesis: Mapping[int, str] | None = None,
              token: str | None = None) -> LeaseGrant:
        """The FULL grant for this syncer's home (a fresh grant, a renewal
        of our token, or a same-holder re-claim) as a ``LeaseGrant`` (an
        int: the term), or NotLeader. ``token`` overrides the one held
        (``None`` = ours; ``""`` = claim afresh). ``genesis`` (or what
        ``register_genesis`` stored) rides along and is registered. A term
        change bumps ``generation`` and fires ``on_lease_change``."""
        from mesh.runtime.trunk_syncer.successor import validate
        contract = validate('home')
        if genesis:
            self.register_genesis(genesis)
        frags = tuple(sorted({int(f) for f in fragment_ids}))
        genesis_json = json.dumps({str(f): d for f, d in sorted(self._genesis.items()) if f in frags}, sort_keys=True)
        use_token = self.token if token is None else str(token)
        claimer = getattr(self, "_term_claimer", None)
        from mesh.runtime.backbone.trunk_auth import TERM_REQUEST_HEADER

        def _ask_relay(tok: str, want_term: int):
            md = (
                list(self._home_auth.rpc_metadata("TrunkLease", {"fragments": list(frags), "token": tok}))
                if self._home_auth is not None
                else []
            )
            if want_term:
                # signed terms: the term this home holds the validators' grants for; the relay follows it
                md.append((TERM_REQUEST_HEADER, str(int(want_term))))
            got = self._call(
                lambda stub: stub.TrunkLease(
                    pb.TrunkLeaseClaim(
                        run_id=self.run_id, fragment_ids=list(frags), holder_id=self.holder_id,
                        ttl_s=self.lease_ttl_s, token=tok,
                        genesis_json=genesis_json if genesis_json != "{}" else "",
                        protocol_revision=2 if contract else 0,
                        successor_config_sha256=contract.get('config_sha256', ''),
                    ),
                    timeout=self.timeout_s,
                    **({"metadata": md} if md else {}),
                ),
                what="lease",
            )
            now = time.time()
            return got, {
                "granted": bool(got.granted), "reason": str(got.reason), "term": int(got.term),
                "holder_id": int(got.holder_id), "expires_in_s": float(got.expires_in_s),
                "home": str(got.home), "token": str(got.token), "expires_at": float(got.expires_at),
                "ttl_s": float(got.ttl_s or got.expires_in_s), "expires_at_local": now + float(got.expires_in_s),
            }

        held = 0
        if claimer is not None and callable(getattr(claimer, "held_term", None)):
            if not self._leader and callable(getattr(claimer, "forget", None)):
                # not leading (a start, a released or lost lease, a deposed home): the grants this home
                # led under before are no reason to lead again; the validators are asked anew
                claimer.forget(frags)
            held = int(claimer.held_term(frags))
        grant, out = _ask_relay(use_token, held)
        if not grant.granted:
            self._leader = False
            self._record(f"lease_refused:{grant.reason}")
            raise NotLeader(str(grant.reason), out)
        if claimer is not None:
            # Sealed legacy_trunk_home.signed_terms: what the relay answered says that the lease is this
            # home's, not at which term. The term is the one the validators granted to this home's own
            # key (kept while a quorum of them affirms it; the next term when this home holds none),
            # checked on every grant, renewals included; a relay that tells two homes one term gets
            # two homes at two terms, of which the validators' newest stands.
            try:
                granted_term = claimer(frags, int(grant.term))
            except Exception as exc:  # noqa: BLE001 - refused, or the authority does not answer: no term
                self._leader = False
                self._record("lease_refused:term_not_granted")
                raise NotLeader(f"term_not_granted: {str(exc)[:200]}", out) from exc
            granted_term = int(grant.term) if granted_term is None else int(granted_term)
            if granted_term != int(grant.term):
                # the relay runs the lease at the granted term, or this home does not lead through it
                grant, out = _ask_relay(str(grant.token), granted_term)
                if not grant.granted or int(grant.term) != granted_term:
                    self._leader = False
                    self._record("lease_refused:relay_not_at_granted_term")
                    raise NotLeader(f"relay_not_at_granted_term: granted {granted_term}, relay answered "
                                    f"{str(grant.reason)} term {int(grant.term)}", out)
        changed = self.term != 0 and int(grant.term) != self.term
        if changed:
            self._generation += 1
            self._record("lease_term_changes")
        self.term = int(grant.term)
        self.token = str(grant.token)
        # Our own clock + the relay's ttl: never trust a remote wall clock.
        self.lease_expires_at = out["expires_at_local"]
        self._lease_fragments = frags
        self._leader = True
        self.lease_lost = False
        self._record(f"lease_{grant.reason}")
        result = LeaseGrant(out, generation=self._generation)
        self.last_grant = result
        if changed and self.on_lease_change is not None:
            try:
                self.on_lease_change(result)
            except Exception:  # noqa: BLE001 - a callback never breaks the lease path
                logger.exception("trunk syncer transport: on_lease_change failed")
        if self.auto_renew:
            self._start_renewal(float(grant.expires_in_s))
        return result

    def renew_lease(self, credentials: Mapping[str, Any] | None = None, fragment_ids: Sequence[int] | None = None) -> LeaseGrant:
        """S1a's renewal hook: renew with the held (or given) credentials
        for the held (or given) fragments; the grant's term MUST equal the
        old one (the core abandons its rounds otherwise)."""
        token = None if credentials is None else str(credentials.get("token", self.token))
        frags = self._lease_fragments if fragment_ids is None else tuple(int(f) for f in fragment_ids)
        return self.lease(frags, token=token)

    def release_lease(self, credentials: Mapping[str, Any] | None = None, fragment_ids: Sequence[int] | None = None) -> bool:
        """Give the lease up so a successor mints term + 1 at once."""
        token = self.token if credentials is None else str(credentials.get("token", self.token))
        frags = list(self._lease_fragments if fragment_ids is None else (int(f) for f in fragment_ids))
        md = (
            self._home_auth.rpc_metadata("TrunkLeaseRelease", {"fragments": list(frags), "token": token})
            if self._home_auth is not None
            else None
        )
        grant = self._call(
            lambda stub: stub.TrunkLeaseRelease(
                pb.TrunkLeaseClaim(run_id=self.run_id, fragment_ids=frags, holder_id=self.holder_id, token=token),
                timeout=self.timeout_s,
                **({"metadata": md} if md else {}),
            ),
            what="release_lease",
        )
        self._leader = False
        self._renew_stop.set()
        self._record("lease_released" if grant.granted else "lease_release_refused")
        return bool(grant.granted)

    def _start_renewal(self, ttl_s: float) -> None:
        self._renew_interval_s = max(0.05, ttl_s / 3.0)
        thread = self._renew_thread
        if thread is not None and thread.is_alive():
            return
        self._renew_stop.clear()
        self._renew_thread = _mesh_threads.Thread(
            target=self._renew_loop, name="trunk-syncer-lease", daemon=True,
        )
        self._renew_thread.start()

    def _renew_loop(self) -> None:
        while not self._renew_stop.wait(self._renew_interval_s):
            try:
                self.lease(self._lease_fragments)
                self._record("lease_renewals")
            except NotLeader as exc:
                self._record("lease_renew_refused")
                logger.error("trunk syncer transport: lease lost (%s); publications will be refused", exc.reason)
            except TrunkTransportError as exc:
                self._record("lease_renew_errors")
                logger.warning("trunk syncer transport: lease renewal failed: %s", exc)

    def _lease_fields(self) -> dict:
        return {"holder_id": self.holder_id, "lease_token": self.token}

    # -- SyncerTransport ----------------------------------------------------
    def pull_envelopes(
        self, fragment_ids: Sequence[int], since_seq: int | Mapping[int, int], *,
        max_envelopes: int = 0, max_bytes: int = 0, live: bool = False,
    ) -> list[tuple[int, Any, dict[tuple[str, str], bytes]]]:
        """[(seq, Envelope, {(cls, kind): bytes})] above the cursor(s), in
        global seq order: one ``since_seq`` for every fragment (advance it
        to the last seq received), or a per-fragment mapping. With ``live``
        (the syncer's live loop under the sealed ``skip_stale_pull``) the relay
        returns an envelope built for a version below the fragment's committed
        head WITHOUT its packets (an empty mapping)."""
        if isinstance(since_seq, Mapping):
            cursors = {int(f): int(since_seq.get(int(f), 0)) for f in fragment_ids}
        else:
            cursors = {int(f): int(since_seq) for f in fragment_ids}
        request = pb.TrunkPullRequest(
            run_id=self.run_id,
            cursors=[pb.TrunkEnvelopeCursor(fragment_id=f, since_seq=s) for f, s in sorted(cursors.items())],
            max_envelopes=int(max_envelopes), max_bytes=int(max_bytes),
        )
        md = (
            self._home_auth.rpc_metadata(
                "TrunkPullEnvelopes", th.pull_auth_detail(cursors, int(max_envelopes), int(max_bytes)),
            )
            if self._home_auth is not None
            else None
        )
        if live:
            md = list(md or ()) + [("x-mesh-trunk-pull-live", "1")]
        started = time.monotonic()
        try:
            parsed = self._call(
                lambda stub: list(th.parse_envelope_stream(stub.TrunkPullEnvelopes(
                    request, timeout=self.timeout_s, **({"metadata": md} if md else {}),
                ))),
                what="pull_envelopes",
            )
        finally:
            elapsed = time.monotonic() - started
            self._record("pull_envelopes_seconds", elapsed)
            self._record("pull_envelopes_calls")
            if len(fragment_ids) == 1:
                with self._metrics_lock:
                    self.metrics[f"fragment.{int(fragment_ids[0])}.pull_page_s"] = elapsed
        out = []
        for header, packets in parsed:
            raw_env = json.loads(header.envelope_json)
            learner_auth = raw_env.pop("_learner_auth", None) if isinstance(raw_env, dict) else None
            env_plain = th.check_envelope(raw_env)
            env_obj = self._to_type("Envelope", env_plain)
            if isinstance(learner_auth, dict) and learner_auth:
                try:
                    object.__setattr__(env_obj, "_learner_auth", learner_auth)
                except Exception:
                    pass
            pkts = {(str(m.cls), str(m.kind)): data for m, data in zip(header.packets, packets)}
            if self.expand_kept_offers:
                pkts = self._expand_kept(env_plain, header, pkts)
            out.append((int(header.seq), env_obj, pkts))
        self._record("envelopes_pulled", float(len(out)))
        return out

    _KEPT_FRAMES_TRACKED = 65536

    def _expand_kept(self, env_plain: Mapping[str, Any], header: Any, pkts: dict) -> dict:
        """Sealed offers_stay_compact: every packet of one pulled envelope that the relay kept in the
        compact coding, expanded to the frame the envelope names. The bound of each expansion is the
        length the SIGNED envelope declares for that packet. A packet that does not expand within it
        is handed on as it came: the home's intake then finds that its bytes are not the ones the
        envelope names and treats the offer as it treats any such offer. Nothing is verified here that
        intake does not verify again (length and content id of every packet, syncer.py)."""
        from mesh.runtime.backbone import csrc_compact as _cc

        declared: dict[tuple[str, str], tuple[str, int]] = {}
        for lane in env_plain.get("lanes") or ():
            declared[(str(lane["cls"]), "fresh")] = (str(lane["fresh_cid"]), int(lane["fresh_bytes"]))
            if lane.get("debt_cid"):
                declared[(str(lane["cls"]), "debt")] = (str(lane["debt_cid"]), int(lane["debt_bytes"]))
        kept_cid = {(str(m.cls), str(m.kind)): str(m.cid) for m in header.packets}
        out = dict(pkts)
        for key, data in pkts.items():
            if not _cc.is_compact(data) or key not in declared:
                continue
            frame_cid, frame_bytes = declared[key]
            try:
                frame = _cc.expand(data, max_bytes=frame_bytes)
            except _cc.CompactError:
                self._record("pull_kept_frames_malformed")
                continue
            out[key] = frame
            self._record("pull_kept_frames_expanded")
            self._record("pull_kept_bytes", float(len(data)))
            self._record("pull_kept_expanded_bytes", float(len(frame)))
            with self._metrics_lock:
                # where the relay holds this frame, for a later read of it by content id (fetch_blob)
                self._kept_frames.pop(frame_cid, None)
                self._kept_frames[frame_cid] = (kept_cid.get(key, ""), frame_bytes)
                while len(self._kept_frames) > self._KEPT_FRAMES_TRACKED:
                    self._kept_frames.popitem(last=False)
        return out

    def _home_read_md(self, rpc: str, detail: dict) -> dict:
        """The home's signature for a home-only read, as call keyword
        arguments (a fresh timestamp per attempt). Empty without a home key."""
        if self._home_auth is None:
            return {}
        return {"metadata": self._home_auth.rpc_metadata(rpc, detail)}

    def fetch_blob(self, cid: str) -> bytes:
        """Fetch one durably-stored packet/blob by CID from the local home relay
        (supports zero-RAM canonical streaming merge without duplicating packets)."""
        kept = None
        if self.expand_kept_offers:
            # sealed offers_stay_compact: a frame this home pulled in the compact coding is held by the
            # relay under the content id of the bytes it kept, not under the frame's
            with self._metrics_lock:
                kept = self._kept_frames.get(str(cid))
        if kept is not None and kept[0]:
            from mesh.runtime.backbone import csrc_compact as _cc
            from mesh.runtime.backbone.store import BlobStore as _BlobStore

            kept_id, frame_bytes = kept
            req = pb.TrunkBlobRequest(run_id=self.run_id, cid=kept_id)
            chunks = self._call(
                lambda stub: [bytes(c.payload) for c in stub.TrunkHomeFetchBlob(
                    req, timeout=self.timeout_s, **self._home_read_md("TrunkHomeFetchBlob", {"cid": kept_id}),
                )],
                what="fetch_blob",
            )
            self._record("blobs_fetched")
            try:
                frame = _cc.expand(b"".join(chunks), max_bytes=int(frame_bytes))
            except _cc.CompactError as exc:
                raise TrunkTransportError(f"fetch_blob: the kept frame of {cid} does not expand: {exc}") from exc
            if _BlobStore.cid_of(frame) != str(cid):
                raise TrunkTransportError(f"fetch_blob: the kept frame of {cid} expands to other bytes")
            return frame
        req = pb.TrunkBlobRequest(run_id=self.run_id, cid=str(cid))
        chunks = self._call(
            lambda stub: [bytes(c.payload) for c in stub.TrunkHomeFetchBlob(
                req, timeout=self.timeout_s, **self._home_read_md("TrunkHomeFetchBlob", {"cid": str(cid)}),
            )],
            what="fetch_blob",
        )
        self._record("blobs_fetched")
        return b"".join(chunks)

    def pull_envelope_pages(self, cursors: Mapping[int, int]):
        """Read one bounded page per fragment concurrently, in caller order.

        Each fragment retains its own page cap and cursor, so a busy fragment
        cannot consume another fragment's budget. Reads never mutate syncer
        state; the caller applies pages on its existing single thread. On a
        failed page, completed earlier pages may be consumed; remaining reads
        finish before this call exits and are safely replayed from old cursors.
        """
        entries = list(cursors.items())
        if not entries:
            return
        workers = max(1, min(int(self.envelope_pull_workers), len(entries)))
        with _mesh_threads.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trunk-home-pull") as pool:
            # the mark is passed only when set: without the sealed key the call is the one it always was
            extra = {"live": True} if bool(getattr(self, "live_pull", False)) else {}
            pending = [(fragment, pool.submit(self.pull_envelopes, [fragment], cursor, **extra))
                       for fragment, cursor in entries]
            for fragment, future in pending:
                yield fragment, future.result()

    def _call_commit(self, fn: Callable[[Any], Any], *, what: str) -> Any:
        """Issue a control/commit RPC over the dedicated commit channel (never
        head-of-line blocked behind bulk ``TrunkPullEnvelopes`` streams)."""
        if self._commit_stubs is self._stubs:
            return self._call(fn, what=what)
        delay = self.backoff_s
        last: BaseException | None = None
        for attempt in range(self.max_attempts):
            try:
                return fn(self._commit_stubs.stub())
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                last = exc
                self._record(f"rpc_errors:{what}")
                if code not in _RETRYABLE or attempt == self.max_attempts - 1:
                    raise TrunkTransportError(f"{what}: {th.rpc_status(exc)}") from exc
                logger.warning("trunk commit transport %s failed (%s), retrying", what, th.rpc_status(exc))
                self._commit_stubs.rotate()
                time.sleep(delay)
                delay = min(self.backoff_max_s, delay * 2)
            except th.TrunkHomeError as exc:
                raise TrunkTransportError(f"{what}: {exc}") from exc
        raise TrunkTransportError(f"{what}: {last!r}")

    def _publish_phase(self, what: str, rec: Mapping | None, blob: bytes | None, **fields) -> dict:
        if getattr(self, "_term_claimer", None) is not None and not self._leader:
            # Sealed legacy_trunk_home.signed_terms: this home's last lease call ended without a term the
            # validators grant it (a quorum no longer affirms its term: another home was granted a later
            # one; or the term authority did not answer). The relay's lease table may still run the old
            # lease and would take the publication: the relay is not who says whose term it is. Nothing
            # leaves this home until a lease call succeeds under a grant again. (Before this check a home
            # that logged "lease lost; publications will be refused" went on committing at its old term
            # until the relay's lease ran out: 52 s in a real-process run.)
            self._record(f"{what}_refused:term_not_granted")
            self.lease_lost = True
            if self.on_lease_change is not None:
                try:
                    self.on_lease_change(None)
                except Exception:  # noqa: BLE001
                    logger.exception("trunk syncer transport: on_lease_change failed")
            raise TrunkRefused("lease_lost", {"accepted": False, "reason": "lease_lost", "outcome": "term_not_granted"})
        md = None
        if self._home_auth is not None:
            detail = {
                "phase": str(fields.get("phase", "")),
                "fragment_id": int(rec["fragment_id"]) if rec is not None else int(fields.get("fragment_id", 0)),
                "version": int(rec["version"]) if rec is not None else int(fields.get("version", 0)),
                "blob_cid": str(rec.get("blob_cid", "")) if rec is not None else str(fields.get("blob_cid", "")),
            }
            md = self._home_auth.rpc_metadata("TrunkPublishVersion", detail)
            if rec is not None:
                md.extend(self._home_auth.record_proof_metadata(rec))
        ack = self._call_commit(
            lambda stub: stub.TrunkPublishVersion(
                th.publish_frames(self.run_id, rec, blob, **self._lease_fields(), **fields),
                timeout=self.timeout_s,
                **({"metadata": md} if md else {}),
            ),
            what=what,
        )
        out = {
            "accepted": bool(ack.accepted), "reason": str(ack.reason),
            "head_version": int(ack.head_version), "head_digest": str(ack.head_digest),
            "term": int(ack.term), "outcome": str(ack.outcome), "sealed": bool(ack.sealed),
        }
        if not ack.accepted:
            self._record(f"{what}_refused:{ack.reason}")
            if ack.reason == "lease_lost":
                self._leader = False
                self.lease_lost = True
                if self.on_lease_change is not None:
                    try:
                        self.on_lease_change(None)
                    except Exception:  # noqa: BLE001
                        logger.exception("trunk syncer transport: on_lease_change failed")
            raise TrunkRefused(str(ack.reason), out)
        self._record(f"{what}:{ack.reason}")
        return out

    def publish(self, record: Any, blob: bytes | None) -> dict:
        """One call, the full order enforced by the home: durable blob ->
        record row (uncommitted) -> committed flag + head swap. Returns the
        ack; raises TrunkRefused for anything but accepted / duplicate."""
        return self._publish_phase("publish", th.check_record(record), blob)

    # -- phased commit (S1a's TrunkSyncer drives the order itself) ---------
    def put_blob(self, fragment_id: int, version: int, cid: str, blob: bytes) -> dict:
        """(1) the version blob durable at the home, verified against ``cid``
        (idempotent by content). Nothing names it until put_record."""
        blob = bytes(blob)
        if th.BlobStore.cid_of(blob) != str(cid):
            raise TrunkRefused("blob_mismatch")
        return self._publish_phase(
            "put_blob", None, blob, phase="blob", fragment_id=int(fragment_id), version=int(version),
            blob_cid=str(cid), term=int(self.term),
        )

    def put_record(self, record: Any, committed: bool = False) -> dict:
        """(2) the record row fsync'd UNCOMMITTED and invisible to
        FetchVersion; ``committed=True`` stages AND commits under one home
        lock (the blob must already be at the home via put_blob).
        Idempotent by (fragment, version, record hash)."""
        rec = th.check_record(record)
        return self._publish_phase(
            "put_record", rec, None, phase="stage_commit" if committed else "record",
        )

    def commit_record(self, record: Any) -> dict:
        """(3) compare-and-swap commit at the home on (fragment, version-1,
        prev_digest, term) and our exact unexpired lease: committed flag +
        head swap in one transaction. Idempotent; a lower / forged term, a
        lapsed lease, a moved head or a different staged row is a
        TrunkRefused."""
        return self._publish_phase("commit_record", th.check_record(record), None, phase="commit")

    def version_state(self, fragment_id: int, version: int) -> dict:
        resp = self._call(
            lambda stub: stub.TrunkVersionState(
                pb.TrunkVersionStateRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id), version=int(version),
                ),
                timeout=self.timeout_s,
                **self._home_read_md(
                    "TrunkVersionState", {"fragment_id": int(fragment_id), "version": int(version)},
                ),
            ),
            what="version_state",
        )
        return {
            "outcome": str(resp.outcome), "record_hash": str(resp.record_hash), "term": int(resp.term),
            "blob_present": bool(resp.blob_present), "head_version": int(resp.head_version),
            "head_digest": str(resp.head_digest), "sealed": bool(resp.sealed),
        }

    def reconcile(self, fragment_id: int, version: int) -> str:
        """After a lost reply: the durable outcome of (fragment, version) at
        the home -- "absent" | "uncommitted" | "committed"."""
        return self.version_state(fragment_id, version)["outcome"]

    @staticmethod
    def _payloads_by_name(c: Mapping[str, Any], payloads: Mapping[str, bytes]) -> dict[str, bytes]:
        """``{name: bytes}`` from payloads keyed by name OR by cid (S1a's
        ``_checkpoint`` keys them by cid)."""
        out: dict[str, bytes] = {}
        for name in th.PAYLOAD_NAMES:
            cid = str(c.get(f"{name}_cid", ""))
            data = payloads.get(name)
            if data is None and cid:
                data = payloads.get(cid)
            if data is not None:
                out[name] = bytes(data)
        return out

    def put_checkpoint(self, ckpt: Any, payloads: Mapping[str, bytes], *, wait_replicas: int | None = None,
                       wait_timeout_s: float | None = None) -> dict:
        """Store the checkpoint at the home (durable, ack immediately;
        replication to peers is asynchronous). ``wait_replicas`` blocks HERE
        (never the relay) until that many replicas acknowledged."""
        c = th.check_checkpoint(ckpt)
        named = self._payloads_by_name(c, payloads)
        md = (
            self._home_auth.rpc_metadata(
                "TrunkPutCheckpoint",
                {"fragment_id": int(c["fragment_id"]), "version": int(c["version"]), "digest": str(c.get("digest", ""))},
            )
            if self._home_auth is not None
            else None
        )
        if md is not None:
            # Second signature binding the bytes: the whole checkpoint row and
            # the content id of every payload sent.
            from mesh.runtime.backbone.store import BlobStore
            from mesh.runtime.backbone.trunk_auth import checkpoint_content_detail

            md = list(md) + self._home_auth.content_metadata(
                "TrunkPutCheckpoint",
                checkpoint_content_detail(c, {n: BlobStore.cid_of(bytes(d)) for n, d in named.items()}),
            )
        ack = self._call(
            lambda stub: stub.TrunkPutCheckpoint(
                th.checkpoint_frames(self.run_id, c, named, replicate=True, **self._lease_fields()),
                timeout=self.checkpoint_timeout_s,
                **({"metadata": md} if md else {}),
            ),
            what="put_checkpoint",
        )
        out = {
            "accepted": bool(ack.accepted), "reason": str(ack.reason),
            "replicas": int(ack.replicas), "replica_errors": list(ack.replica_errors),
            "replication": str(ack.replication), "required": int(ack.required),
        }
        if not ack.accepted:
            self._record(f"checkpoint_refused:{ack.reason}")
            raise TrunkRefused(str(ack.reason), out)
        self._record("checkpoints_put")
        if wait_replicas is not None:
            out = self.wait_checkpoint_replicas(
                int(c["fragment_id"]), int(c["version"]), min_replicas=wait_replicas,
                timeout_s=self.checkpoint_timeout_s if wait_timeout_s is None else wait_timeout_s,
            )
        return out

    def checkpoint_state(self, fragment_id: int, version: int | None = None) -> dict:
        """``{stored, version, replicas, required, replication, replica_errors}``
        of a checkpoint (replication: pending | done | partial | none | absent)."""
        resp = self._call(
            lambda stub: stub.TrunkCheckpointState(
                pb.TrunkCheckpointStateRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id),
                    version=-1 if version is None else int(version),
                ),
                timeout=self.timeout_s,
                **self._home_read_md(
                    "TrunkCheckpointState",
                    {"fragment_id": int(fragment_id), "version": -1 if version is None else int(version)},
                ),
            ),
            what="checkpoint_state",
        )
        return {
            "stored": bool(resp.stored), "version": int(resp.version), "replicas": int(resp.replicas),
            "required": int(resp.required), "replication": str(resp.replication),
            "replica_errors": list(resp.replica_errors),
        }

    def wait_checkpoint_replicas(
        self, fragment_id: int, version: int, *, min_replicas: int | None = None,
        timeout_s: float = 600.0, poll_s: float = 0.2,
    ) -> dict:
        """Block until the checkpoint reached ``min_replicas`` (default: the
        relay's required count) or the worker finished below it; raises
        TrunkRefused('replication_timeout') when neither happens in time.
        Separate from put_checkpoint so the commit path never waits."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            state = self.checkpoint_state(fragment_id, version)
            need = int(state["required"]) if min_replicas is None else int(min_replicas)
            if state["stored"] and (state["replicas"] >= need or state["replication"] in ("done", "none")):
                self._record("checkpoint_replicated")
                return state
            if state["replication"] == "partial":
                self._record("checkpoint_replication_partial")
                return state
            if time.monotonic() >= deadline:
                self._record("checkpoint_replication_timeouts")
                raise TrunkRefused("replication_timeout", state)
            time.sleep(poll_s)

    def get_checkpoint(self, fragment_id: int, version: int | None = None) -> tuple[Any, dict[str, bytes]] | None:
        """(Checkpoint, {name: bytes}) for the newest (None) or exact version."""
        found = self._call(
            lambda stub: th.parse_checkpoint_stream(stub.TrunkGetCheckpoint(
                pb.TrunkCheckpointRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id),
                    version=-1 if version is None else int(version), metadata_only=False,
                ),
                timeout=self.checkpoint_timeout_s,
                **self._home_read_md(
                    "TrunkGetCheckpoint",
                    {
                        "fragment_id": int(fragment_id),
                        "version": -1 if version is None else int(version),
                        "metadata_only": False,
                    },
                ),
            ), single=True),
            what="get_checkpoint",
        )
        if not found or not found[0][0].checkpoint_json:
            return None
        header, payloads = found[0]
        if self._checkpoint_keys is not None:
            ckpt = self._verified_checkpoint(int(fragment_id), version, header, payloads)
        else:
            ckpt = th.check_checkpoint(json.loads(header.checkpoint_json))
        # Keyed by cid (what S1a's restore_state / replay index by) AND by
        # name; the bytes objects are shared, not copied.
        both: dict[str, bytes] = dict(payloads)
        for name, data in payloads.items():
            cid = str(ckpt.get(f"{name}_cid", ""))
            if cid:
                both[cid] = data
        return self._to_type("Checkpoint", ckpt), both

    @property
    def verifies_checkpoints(self) -> bool:
        """True when this home checks a registered home's signature on every
        checkpoint it reads from a relay (always, once it has a home key)."""
        return self._checkpoint_keys is not None

    def _verified_checkpoint(
        self, fragment_id: int, version: int | None, header: Any, payloads: Mapping[str, bytes],
    ) -> dict:
        """The checkpoint row of a relay's answer, returned only when a
        registered home signed exactly this row and these payload bytes.
        Raises CheckpointNotAuthentic otherwise. Nothing of the payloads is
        decoded here or before here: they are only hashed."""
        from mesh.runtime.backbone.store import BlobStore
        from mesh.runtime.backbone.trunk_auth import TrunkAuthError, verify_stored_checkpoint_statement

        def refuse(reason: str) -> "CheckpointNotAuthentic":
            self._record("checkpoints_refused_not_authentic")
            exc = CheckpointNotAuthentic(fragment_id, version, reason)
            logger.error("trunk home: %s", exc)
            return exc

        try:
            ckpt = th.check_checkpoint(json.loads(header.checkpoint_json))
        except Exception as exc:  # noqa: BLE001 - an unreadable row is a refusal, not a crash
            raise refuse(f"unreadable checkpoint row ({type(exc).__name__}: {exc})") from exc
        if int(ckpt["fragment_id"]) != int(fragment_id):
            raise refuse(f"asked for fragment {int(fragment_id)}, the relay answered with fragment {ckpt['fragment_id']}")
        if version is not None and int(ckpt["version"]) != int(version):
            raise refuse(f"asked for version {int(version)}, the relay answered with version {ckpt['version']}")
        received = {str(name): BlobStore.cid_of(bytes(data)) for name, data in payloads.items()}
        for name, cid in received.items():
            if name not in th.PAYLOAD_NAMES or str(ckpt.get(f"{name}_cid", "")) != cid:
                raise refuse(f"payload {name!r} is not the one the checkpoint row names")
        try:
            holder = verify_stored_checkpoint_statement(
                th.checkpoint_statement_of_header(header), run_id=self.run_id,
                home_pubkeys=self._checkpoint_keys or {}, ckpt=ckpt, payload_cids=received,
            )
        except TrunkAuthError as exc:
            raise refuse(str(exc)) from exc
        self._record("checkpoints_verified")
        logger.info(
            "trunk home: fragment %d checkpoint v%d verified (signed by registered home %d)",
            int(fragment_id), int(ckpt["version"]), holder,
        )
        return ckpt

    def put_absolute(self, fragment_id: int, version: int, digest: str, blob: bytes, *, term: int | None = None) -> dict:
        """On-demand absolute ``Pub_p(version)`` (replicated by the home)."""
        md = (
            self._home_auth.rpc_metadata(
                "TrunkPutAbsolute",
                {"fragment_id": int(fragment_id), "version": int(version), "digest": str(digest)},
            )
            if self._home_auth is not None
            else None
        )
        if md is not None:
            # Second signature binding the bytes sent.
            from mesh.runtime.backbone.store import BlobStore
            from mesh.runtime.backbone.trunk_auth import absolute_content_detail

            md = list(md) + self._home_auth.content_metadata(
                "TrunkPutAbsolute",
                absolute_content_detail(int(fragment_id), int(version), str(digest), BlobStore.cid_of(bytes(blob))),
            )
        ack = self._call(
            lambda stub: stub.TrunkPutAbsolute(
                th.absolute_put_frames(
                    self.run_id, int(fragment_id), int(version), str(digest), bytes(blob),
                    term=self.term if term is None else int(term), replicate=True,
                    **self._lease_fields(),
                ),
                timeout=self.checkpoint_timeout_s,
                **({"metadata": md} if md else {}),
            ),
            what="put_absolute",
        )
        out = {"accepted": bool(ack.accepted), "reason": str(ack.reason), "cid": str(ack.cid),
               "replicas": int(ack.replicas)}
        if not ack.accepted:
            self._record(f"absolute_refused:{ack.reason}")
            raise TrunkRefused(str(ack.reason), out)
        self._record("absolutes_put")
        return out

    def retain_until(self, fragment_id: int, version: int) -> dict:
        """Ask the home to collect envelopes below ``version``; the home
        clamps to its newest replicated checkpoint (``reason`` clamped) and
        refuses without one (``checkpoint_required``) or from a non-holder
        (``lease_lost``) -- both raise TrunkRefused."""
        term = int(self.term)
        md = (
            self._home_auth.rpc_metadata(
                "TrunkRetainUntil",
                {"fragment_id": int(fragment_id), "version": int(version), "term": term},
            )
            if self._home_auth is not None
            else None
        )
        ack = self._call(
            lambda stub: stub.TrunkRetainUntil(
                pb.TrunkRetainRequest(
                    run_id=self.run_id, fragment_id=int(fragment_id), version=int(version),
                    holder_id=self.holder_id, term=term, lease_token=self.token,
                ),
                timeout=self.timeout_s,
                **({"metadata": md} if md else {}),
            ),
            what="retain_until",
        )
        out = {"accepted": bool(ack.accepted), "reason": str(ack.reason),
               "retain_until": int(ack.retain_until), "collected": int(ack.collected),
               "covered": int(ack.covered)}
        if not ack.accepted:
            self._record(f"retain_refused:{ack.reason}")
            raise TrunkRefused(str(ack.reason), out)
        self._record("retain_calls")
        self._record("envelopes_collected", float(ack.collected))
        if ack.reason == "clamped":
            self._record("retain_clamped")
        return out

    def close(self) -> None:
        self._renew_stop.set()
        thread = self._renew_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        if getattr(self, "_commit_stubs", None) is not None and self._commit_stubs is not self._stubs:
            self._commit_stubs.close()
        super().close()
