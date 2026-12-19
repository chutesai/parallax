"""Parallax dynamic-fleet participant (package L1): rank-side environment and pulled view.

The supervisor process runs :mod:`mesh.participant.boot` (discovery, head
acceptance, relay selection, Join) and :mod:`mesh.participant.session`
(heartbeats, verified TrainerView polling). Ranks only see the environment
below, set from ``BootResult.rank_env``. The join token is never part of it.

This module is imported by the trainer before any backend initializes, so it
uses only the standard library and the shared wire codec.

Rank environment (set from ``BootResult.rank_env``; dyn mode is ``PARALLAX_DYN_HANDOFF_FD``
being present, because package D sets that and drops any relay-endpoint variable):

``PARALLAX_DYN_PARTICIPANT_ID``  64-hex participant id (B1.7)
``PARALLAX_DYN_INCARNATION``     JoinReply incarnation (>= 1)
``PARALLAX_DYN_RUN_ID`` / ``PARALLAX_DYN_RUN_GENESIS_ID`` / ``PARALLAX_DYN_LINEAGE_ID``
``PARALLAX_DYN_COMPOSER_BASE`` / ``PARALLAX_DYN_COMPOSER_COUNT``  JoinReply composers
``PARALLAX_DYN_RUN_VERSION``    accepted RunObject version (legacy default: 1)

The selected relay (endpoint + PeerId) is NOT in the environment: it travels in every
MAC'd delivery frame, and the session sends one before any rank starts.
Package D additionally gives every rank ``PARALLAX_DYN_HANDOFF_FD``: the number of the
read end of a one-way pipe from the supervisor (round 4). Frames are ``u32be(len) || bytes``.
Frame 1 is the 32-byte per-boot handoff key; every later frame is a delivery sealed by the
session (HMAC-SHA256 under that key). One reader thread per rank process keeps ONE current
state; every controls reader consumes from it. Nothing touches the filesystem.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import threading
from dataclasses import dataclass
from typing import Callable, Mapping

ENV_PARTICIPANT_ID = "PARALLAX_DYN_PARTICIPANT_ID"
ENV_INCARNATION = "PARALLAX_DYN_INCARNATION"
ENV_RUN_ID = "PARALLAX_DYN_RUN_ID"
ENV_RUN_GENESIS_ID = "PARALLAX_DYN_RUN_GENESIS_ID"
ENV_LINEAGE_ID = "PARALLAX_DYN_LINEAGE_ID"
ENV_COMPOSER_BASE = "PARALLAX_DYN_COMPOSER_BASE"
ENV_COMPOSER_COUNT = "PARALLAX_DYN_COMPOSER_COUNT"
ENV_RUN_VERSION = "PARALLAX_DYN_RUN_VERSION"
ENV_HANDOFF_FD = "PARALLAX_DYN_HANDOFF_FD"
HANDOFF_KEY_BYTES = 32
HANDOFF_DOMAIN = b"parallax/rank-handoff/v1\x00"

RANK_ENV_KEYS = (
    ENV_PARTICIPANT_ID, ENV_INCARNATION, ENV_RUN_ID,
    ENV_RUN_GENESIS_ID, ENV_LINEAGE_ID, ENV_COMPOSER_BASE, ENV_COMPOSER_COUNT,
)

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEXANY = re.compile(r"^(?:[0-9a-f]{2})+$")
_UINT = re.compile(r"^(?:0|[1-9][0-9]{0,19})$")


class DynEnvError(ValueError):
    """The dyn rank environment is incomplete or malformed."""


@dataclass(frozen=True)
class RankEnv:
    participant_id: str
    incarnation: int
    run_id: str
    run_genesis_id: str
    lineage_id: str
    composer_base: int
    composer_count: int
    run_version: int = 1


def dyn_mode(env: Mapping[str, str] | None = None) -> bool:
    """Dyn mode is exactly ``PARALLAX_DYN_HANDOFF_FD`` being present (set only by package D)."""
    return ENV_HANDOFF_FD in (os.environ if env is None else env)


def check_hostport(value: str) -> str:
    """``a.b.c.d:port`` or ``[v6]:port``; IP literals only (the endpoint came from a signed record)."""
    if not isinstance(value, str) or not value:
        raise DynEnvError("relay endpoint must be host:port")
    if value.startswith("["):
        host, sep, port = value[1:].partition("]:")
    else:
        host, sep, port = value.rpartition(":")
    if not sep or not _UINT.fullmatch(port or "x"):
        raise DynEnvError("relay endpoint must be host:port")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        raise DynEnvError("relay endpoint host must be an IP literal") from None
    if (addr.version == 6) != value.startswith("["):
        raise DynEnvError("relay endpoint IPv6 must be bracketed")
    if not 1 <= int(port) <= 65535:
        raise DynEnvError("relay endpoint port out of range")
    return value


def read_rank_env(env: Mapping[str, str] | None = None) -> RankEnv:
    """Parse and check the complete dyn rank environment (fail closed on any gap)."""
    env = os.environ if env is None else env
    missing = [k for k in RANK_ENV_KEYS if not env.get(k)]
    if missing:
        raise DynEnvError("dyn rank environment incomplete: " + ",".join(missing))

    def uint(key: str, low: int) -> int:
        text = env[key]
        if not _UINT.fullmatch(text) or int(text) < low or int(text) > (1 << 64) - 1:
            raise DynEnvError(f"{key} must be an unsigned integer >= {low}")
        return int(text)

    for key, pattern in ((ENV_PARTICIPANT_ID, _HEX64), (ENV_RUN_ID, _HEX32), (ENV_RUN_GENESIS_ID, _HEX32),
                         (ENV_LINEAGE_ID, _HEX32)):
        if not pattern.fullmatch(env[key]):
            raise DynEnvError(f"{key} is malformed")
    version = env.get(ENV_RUN_VERSION, '1')
    if version not in ('1', '2'):
        raise DynEnvError(f"{ENV_RUN_VERSION} must be a supported run version")
    return RankEnv(
        participant_id=env[ENV_PARTICIPANT_ID],
        incarnation=uint(ENV_INCARNATION, 1),
        run_id=env[ENV_RUN_ID],
        run_genesis_id=env[ENV_RUN_GENESIS_ID],
        lineage_id=env[ENV_LINEAGE_ID],
        composer_base=uint(ENV_COMPOSER_BASE, 0),
        composer_count=uint(ENV_COMPOSER_COUNT, 1),
        run_version=int(version),
    )


# ---------------------------------------------------------------------------- frames on D's pipe

MAX_FRAME_BYTES = 2 * 1024 * 1024     # [DECISION] a TrainerView is <= 64 KiB; the cap bounds a bad length


def write_frame(fd: int, data: bytes) -> None:
    """``u32be(len) || data`` (D's framing; used by the D test double and by D)."""
    payload = len(data).to_bytes(4, "big") + bytes(data)
    view = memoryview(payload)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _read_exact(fd: int, n: int) -> bytes | None:
    data = b""
    while len(data) < n:
        chunk = os.read(fd, n - len(data))
        if not chunk:
            return None if not data else data
        data += chunk
    return data


def read_frame(fd: int) -> bytes | None:
    """One frame, or None at a clean EOF. A truncated frame or an oversized length raises DynEnvError."""
    head = _read_exact(fd, 4)
    if head is None:
        return None
    if len(head) != 4:
        raise DynEnvError("truncated frame length")
    n = int.from_bytes(head, "big")
    if n > MAX_FRAME_BYTES:
        raise DynEnvError("frame exceeds the cap")
    body = _read_exact(fd, n) if n else b""
    if body is None or len(body) != n:
        raise DynEnvError("truncated frame")
    return body


# ---------------------------------------------------------------------------- sealed deliveries

_RECORD_FIELDS = {
    "v": int, "run_genesis_id": str, "run_id": str, "participant_id": str, "incarnation": int,
    "delivery_seq": int, "head_cid": bytes, "head_seq": int, "valid_until_ms": int, "state": str,
    "relay_endpoint": str, "relay_peer_id": str,
}


def _mac(key: bytes, record: bytes) -> bytes:
    return hmac.new(key, HANDOFF_DOMAIN + record, hashlib.sha256).digest()


def seal_delivery(key: bytes, record: dict) -> bytes:
    """Canonical CBOR ``{record: <canonical record bytes>, mac: HMAC-SHA256(key, domain || record)}``."""
    from mesh.wire import cbor

    if len(key) != HANDOFF_KEY_BYTES:
        raise ValueError("handoff key must be 32 bytes")
    raw = cbor.encode(record)
    return cbor.encode({"record": raw, "mac": _mac(key, raw)})


def open_delivery(data: bytes, key: bytes, rank_env: RankEnv, *, last_seq: int, now_ms: int | None) -> dict:
    """Authenticate and bind one delivery. Raises one DynError; returns the record.

    MAC (constant-time) first; then the closed record shape, run binding,
    participant/incarnation binding, ``delivery_seq > last_seq`` (REPLAY), and - for a
    view - ``now_ms <= valid_until_ms`` (EXPIRED). Nothing is cached across calls.
    """
    from mesh.wire import cbor, envelope
    from mesh.wire.status import DynError, DynStatus

    try:
        outer = cbor.decode(bytes(data))
    except cbor.CanonicalError:
        raise DynError(DynStatus.BAD_CANONICAL, "delivery is not canonical CBOR") from None
    if not isinstance(outer, dict) or set(outer) != {"record", "mac"} or not isinstance(outer["record"], bytes) \
            or not isinstance(outer["mac"], bytes):
        raise DynError(DynStatus.BAD_CANONICAL, "delivery shape")
    if not hmac.compare_digest(outer["mac"], _mac(key, outer["record"])):
        raise DynError(DynStatus.BAD_SIGNATURE, "delivery MAC does not verify")
    try:
        record = cbor.decode(outer["record"])
    except cbor.CanonicalError:
        raise DynError(DynStatus.BAD_CANONICAL, "delivery record") from None
    if not isinstance(record, dict):
        raise DynError(DynStatus.BAD_CANONICAL, "delivery record is not a map")
    state = record.get("state")
    envelope.require_fields(record, _RECORD_FIELDS, {"view_bytes": bytes, "learner_proof": bytes})
    if state not in ("view", "withdrawn") or (state == "view") != ("view_bytes" in record):
        raise DynError(DynStatus.RECORD_REJECTED, "delivery state/view_bytes")
    try:
        check_hostport(record["relay_endpoint"])
    except DynEnvError:
        raise DynError(DynStatus.RECORD_REJECTED, "delivery relay endpoint") from None
    if not _HEXANY.fullmatch(record["relay_peer_id"]):
        raise DynError(DynStatus.RECORD_REJECTED, "delivery relay peer id")
    if (record["run_genesis_id"], record["run_id"]) != (rank_env.run_genesis_id, rank_env.run_id):
        raise DynError(DynStatus.WRONG_RUN, "delivery is for another run")
    if (record["participant_id"], record["incarnation"]) != (rank_env.participant_id, rank_env.incarnation):
        raise DynError(DynStatus.WRONG_INCARNATION, "delivery is for another participant/incarnation")
    if record["delivery_seq"] <= last_seq:
        raise DynError(DynStatus.REPLAY, "delivery is not newer than the last accepted one")
    if state == "view" and now_ms is not None and now_ms > record["valid_until_ms"]:
        raise DynError(DynStatus.EXPIRED, "delivery is past its head's freshness deadline")
    return record


def _view_structure(record: dict, *, supported_run_versions=(1,)) -> dict:
    """Cheap structural/schema checks of the delivered view; authority is the MAC, not this."""
    from mesh.participant.session import check_view_shape
    from mesh.wire import envelope
    from mesh.wire.status import DynError, DynStatus

    body = envelope.open_envelope(record["view_bytes"])["_body"]
    check_view_shape(body, supported_run_versions=supported_run_versions)
    for key in ("run_genesis_id", "run_id", "participant_id", "head_cid", "head_seq"):
        if body[key] != record[key]:
            raise DynError(DynStatus.RECORD_REJECTED, f"view {key} differs from the delivery")
    if body["participant_term"]["incarnation"] != record["incarnation"]:
        raise DynError(DynStatus.RECORD_REJECTED, "view incarnation differs from the delivery")
    return body


@dataclass(frozen=True)
class Delivery:
    seq: int
    record: dict
    body: dict


class RankChannel:
    """The rank's ONE reader of D's pipe and the ONE current delivery state of this process.

    ``start()`` reads frame 1 (the key) synchronously; a missing/short key is DynEnvError.
    A thread then reads frames in order. Each frame is opened with ``open_delivery``
    (MAC, closed shape, run and participant/incarnation binding, ``seq > current seq``)
    and, for a view, structure-checked. Outcomes:

    * valid view -> current state = that delivery;
    * ``withdrawn`` -> no current state;
    * an older/equal seq -> REPLAY, ignored (state unchanged);
    * any other failure (bad MAC, binding, shape) -> fail closed: no current state;
    * EOF (supervisor gone) or a broken frame -> state ``eof``, permanently withdrawn.

    ``current()`` re-checks ``valid_until_ms`` at every call, so expiry needs no new frame.
    Listeners are told on every state change.
    """

    def __init__(self, fd: int, rank_env: RankEnv, *, clock: Callable[[], int] | None = None,
                 log: Callable[[str], None] = print):
        self.fd = int(fd)
        self.rank_env = rank_env
        self._clock = clock or (lambda: __import__("time").time_ns() // 1_000_000)
        self.log = log
        self._key: bytes | None = None
        self._lock = threading.Condition()
        self._delivery: Delivery | None = None
        self.seq = 0
        self.state = "none"
        self.relay: tuple[str, str] | None = None   # (endpoint, peer hex) from the newest authentic frame
        self._learner_proof: bytes | None = None
        self.rejected: list = []
        self._listeners: list[Callable[[], None]] = []
        self._thread: threading.Thread | None = None
        self._stopped = False

    def __repr__(self) -> str:      # never print the key
        return f"RankChannel(fd={self.fd}, state={self.state}, seq={self.seq})"

    def start(self) -> "RankChannel":
        try:
            key = read_frame(self.fd)
        except (DynEnvError, OSError) as exc:
            self._close_fd()
            raise DynEnvError(f"handoff pipe unreadable: {exc}") from None
        if key is None or len(key) != HANDOFF_KEY_BYTES:
            self._close_fd()
            raise DynEnvError("handoff pipe did not start with the 32-byte key")
        self._key = key
        self._thread = threading.Thread(target=self._run, name="parallax-rank-handoff", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopped = True
        self._close_fd()

    def _close_fd(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass

    def _set(self, *, delivery: Delivery | None, state: str, seq: int | None = None) -> None:
        with self._lock:
            self._delivery = delivery
            self.state = state
            if seq is not None:
                self.seq = seq
            listeners = list(self._listeners)
            self._lock.notify_all()
        # LOCK ORDER (round 5): source -> channel. Listeners take the SOURCE lock, so they are
        # called only after the channel lock is released, never while holding it.
        if delivery is None:
            for listener in listeners:
                try:
                    listener()
                except Exception:  # noqa: BLE001 - a listener never stops the reader
                    self.log("parallax_handoff_listener_error")

    def add_invalidation_listener(self, listener: Callable[[], None]) -> None:
        """``listener()`` after every transition to no valid view (withdrawn, rejected, EOF)."""
        with self._lock:
            self._listeners.append(listener)

    def _run(self) -> None:
        from mesh.wire.status import DynError, DynStatus

        while True:
            try:
                frame = read_frame(self.fd)
            except (DynEnvError, OSError):
                frame = None
            if frame is None:
                with self._lock:
                    self._learner_proof = None
                self._set(delivery=None, state="eof")
                if not self._stopped:
                    self.log("parallax_handoff_eof (withdrawn, fail closed)")
                return
            try:
                record = open_delivery(frame, self._key, self.rank_env, last_seq=self.seq, now_ms=None)
                with self._lock:
                    self.relay = (record["relay_endpoint"], record["relay_peer_id"])
                    if "learner_proof" in record:
                        self._learner_proof = bytes(record["learner_proof"])
                    self._lock.notify_all()
                if record["state"] == "withdrawn":
                    self._set(delivery=None, state="withdrawn", seq=record["delivery_seq"])
                    continue
                body = _view_structure(record, supported_run_versions=(self.rank_env.run_version,))
                self._set(delivery=Delivery(record["delivery_seq"], record, body), state="view",
                          seq=record["delivery_seq"])
            except DynError as exc:
                self.rejected.append(exc.status)
                del self.rejected[:-32]
                if exc.status == DynStatus.REPLAY:
                    continue
                # [DECISION] Anything else on the authenticated pipe is corruption: fail closed.
                self._set(delivery=None, state="withdrawn")
                self.log(f"parallax_handoff_rejected reason={exc.status.name}")
            except Exception as exc:  # noqa: BLE001 - malformed view structure etc.
                self.rejected.append(type(exc).__name__)
                self._set(delivery=None, state="withdrawn")

    def learner_proof(self) -> bytes | None:
        """Latest authenticated two-tier learner session proof pushed by the supervisor (N1)."""
        with self._lock:
            return self._learner_proof

    def current(self) -> Delivery | None:
        """The current view delivery if it is still valid NOW (expiry re-checked every call).

        State and clock are read under the channel lock, so no frame can change the answer
        while it is computed."""
        with self._lock:
            d = self._delivery
            if d is None or self._clock() > d.record["valid_until_ms"]:
                return None
            return d

    def is_current(self, seq: int) -> bool:
        """True iff delivery ``seq`` is the current, unexpired view (atomic under the channel lock)."""
        with self._lock:
            d = self._delivery
            return d is not None and d.seq == seq and self._clock() <= d.record["valid_until_ms"]

    def wait_for_relay(self, timeout: float) -> tuple[str, str] | None:
        end = __import__("time").monotonic() + timeout
        with self._lock:
            while self.relay is None and self.state != "eof":
                left = end - __import__("time").monotonic()
                if left <= 0:
                    break
                self._lock.wait(left)
            return self.relay

    def wait_for_seq(self, seq: int, timeout: float = 2.0) -> bool:
        end = __import__("time").monotonic() + timeout
        with self._lock:
            while self.seq < seq:
                left = end - __import__("time").monotonic()
                if left <= 0:
                    return False
                self._lock.wait(left)
            return True


_CHANNEL: RankChannel | None = None
_CHANNEL_LOCK = threading.Lock()


def rank_channel(env: Mapping[str, str] | None = None) -> RankChannel:
    """This process's RankChannel, started once from ``PARALLAX_DYN_HANDOFF_FD``."""
    global _CHANNEL
    with _CHANNEL_LOCK:
        if _CHANNEL is not None:
            return _CHANNEL
        env = os.environ if env is None else env
        text = env.get(ENV_HANDOFF_FD, "")
        if not _UINT.fullmatch(text or "x"):
            raise DynEnvError(f"{ENV_HANDOFF_FD} must name an inherited fd")
        _CHANNEL = RankChannel(int(text), read_rank_env(env)).start()
        return _CHANNEL


def current_relay_endpoint(*, timeout_s: float = 60.0) -> str:
    """The relay endpoint carried by this process's newest authentic delivery.

    Routing only (not control authority). The session sends a delivery before any rank
    starts and D replays the last frame to every (re)started rank, so the relay normally
    arrives with the key. Waits at most ``timeout_s`` for the first one; no environment
    variable or file is a fallback. Raises DynEnvError when there is none.
    """
    channel = rank_channel()
    relay = channel.wait_for_relay(timeout_s)
    if relay is None:
        raise DynEnvError("no authenticated relay delivery arrived on the handoff pipe")
    return relay[0]


def _reset_channel_for_tests() -> None:
    global _CHANNEL
    with _CHANNEL_LOCK:
        if _CHANNEL is not None:
            _CHANNEL.stop()
        _CHANNEL = None


def _pulled_base():
    from mesh.runtime.runtime_controls import PulledControlsSource

    return PulledControlsSource


class GuardedPulledSource(_pulled_base()):
    """L1's pulled source on top of H's ``PulledControlsSource`` (round 6: the real seam).

    H's RuntimeControls installs only through ``consume(install)``; H's base holds its own
    lock across ``install`` and ``withdraw``. L1 adds an OUTER guard: ``consume`` takes the
    guard, re-validates the channel (``is_current`` reads state, seq and expiry under the
    CHANNEL lock), and only then enters H's ``consume`` (base lock) which runs ``install``.
    ``withdraw`` takes the guard, forgets the seq and calls H's ``withdraw`` (base lock,
    which also makes RuntimeControls clear installed pulled documents/orders on its next
    poll). So after ``withdraw`` returns no install can start or be in flight.

    LOCK ORDER, everywhere: guard -> channel lock (released) -> H base lock. The channel
    never calls into a source while holding its own lock. ``install`` must not re-enter the
    source (H's rule). ``offer`` queues authenticated bytes through H's ``apply_pulled``;
    any other ``apply_pulled`` caller is ignored.
    """

    def __init__(self, channel: RankChannel):
        super().__init__()
        self._guard = threading.Lock()
        self._channel = channel
        self._seq: int | None = None
        channel.add_invalidation_listener(self.withdraw)

    def offer(self, seq: int, view_bytes: bytes) -> None:
        with self._guard:
            if seq == self._seq:
                return
            self._seq = seq
            super().apply_pulled(bytes(view_bytes))

    def apply_pulled(self, view_bytes: object) -> None:   # unauthenticated input is ignored
        return

    def consume(self, install: Callable[[bytes], object]) -> bool:
        with self._guard:
            if self._seq is None or not self._channel.is_current(self._seq):
                return False
            return super().consume(install)

    def snapshot(self) -> tuple[int, bytes | None]:
        with self._guard:
            epoch, raw = super().snapshot()
            if raw is None or self._seq is None or not self._channel.is_current(self._seq):
                return epoch, None
            return epoch, raw

    def withdraw(self) -> None:
        with self._guard:
            self._seq = None
            super().withdraw()


class ViewFeeder:
    """One controls reader: takes the channel's current state, never a file.

    Valid view: bind ``(participant_id, incarnation, participant_term)`` and (rank 0, or every
    rank for an independent reader) offer the bytes to the guarded source. No valid state
    (withdrawn, expired, EOF): call ``source.withdraw()`` once per transition.
    """

    def __init__(self, controls, source, channel: RankChannel, *, rank: int, interval_s: float = 1.0,
                 every_rank: bool = False, log: Callable[[str], None] = print):
        self.controls, self.source, self.channel = controls, source, channel
        self.rank = int(rank)
        self.interval_s = float(interval_s)
        self.every_rank = bool(every_rank)
        self.log = log
        self.applied_seq = 0
        self.withdrawn = False
        self._bound: tuple[str, int, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="parallax-view-feeder", daemon=True)

    def start(self) -> "ViewFeeder":
        self.poll_once()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def poll_once(self) -> bool:
        current = self.channel.current()
        if current is None:
            if not self.withdrawn:
                self.withdrawn = True
                self.applied_seq = 0
                self.source.withdraw()
            return False
        if current.seq == self.applied_seq:
            return False
        self.withdrawn = False
        term = current.body["participant_term"]
        ident = (current.body["participant_id"], int(term["incarnation"]), int(term["participant_term"]))
        if ident != self._bound:
            self.controls.bind_participant(*ident)
            self._bound = ident
        if self.rank == 0 or self.every_rank:
            offer = getattr(self.source, "offer", None)
            if offer is not None:
                offer(current.seq, current.record["view_bytes"])
        self.applied_seq = current.seq
        return True

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 - the step loop never sees feeder errors
                self.log(f"parallax_view_feeder_error {type(exc).__name__}")


def dyn_runtime_controls(*, rank: int, env: Mapping[str, str] | None = None,
                         log: Callable[[str], None] | None = None, interval_s: float = 1.0,
                         every_rank: bool = False):
    """RuntimeControls for dyn mode fed only from this process's RankChannel (no file source).

    ``every_rank=False`` is the broadcast reader (rank 0 takes the bytes, followers install
    rank 0's broadcast); ``every_rank=True`` is an independent per-process reader (the
    fold-time owner reader). Returns ``(controls, feeder)``. Static mode never calls this.
    """
    from mesh.runtime import runtime_controls as rc

    env = os.environ if env is None else env
    channel = rank_channel(env)
    try:
        poll_every = int(str(env.get(rc.ENV_POLL_EVERY, rc.DEFAULT_POLL_EVERY)).strip() or rc.DEFAULT_POLL_EVERY)
    except ValueError:
        poll_every = rc.DEFAULT_POLL_EVERY
    kwargs = {} if log is None else {"log": log}
    source = GuardedPulledSource(channel)
    controls = rc.RuntimeControls(None, rank=rank, poll_every=poll_every, pulled=source, **kwargs)
    feeder = ViewFeeder(controls, source, channel, rank=rank, interval_s=interval_s, every_rank=every_rank,
                        log=log or (lambda line: print(line, flush=True))).start()
    return controls, feeder
