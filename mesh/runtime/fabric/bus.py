"""Message + blob bus. In-process for tests; sidecar for production.

Control envelopes travel on isolated plane topics. Bulk lives in a
content-addressed store and is PUSHED to the destination syncer so a
trainer never has to be fetched from (INV-2).
"""

from __future__ import annotations

from mesh.runtime import threads as _mesh_threads

import fcntl
import hashlib
import json
import logging
import os
import random
import tempfile
import threading
import time
from collections import defaultdict, deque

from mesh.runtime.fabric.identity import NodeIdentity, Role
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, stamp_identity
from mesh.runtime.fabric.sidecar import (
    Sidecar,
    SidecarError,
    SidecarTerminalError,
)
from mesh.runtime.fabric.transport import InProcessFabric, PeerEndpoint

logger = logging.getLogger("fabric.bus")


def relay_peer_ids() -> set[str]:
    """libp2p peer ids of the three plane homes.

    Trainers must mesh ONLY these. Kad/identify also dials sibling trainers;
    those extra edges flood dest-addressed Poll/Deliver to every box and
    fill gossipsub send queues (ae40 n0 ``Send Queue full`` to n2).
    """
    from mesh.runtime.fabric.channels import channel_peers

    ids: set[str] = set()
    for addr in os.environ.get("MESH_FABRIC_BOOTSTRAP", "").split(","):
        addr = addr.strip()
        if "/p2p/" in addr:
            ids.add(addr.rsplit("/p2p/", 1)[-1].strip())
    for peer in channel_peers().values():
        peer = (peer or "").strip()
        if peer:
            ids.add(peer)
    for name in (
        "MESH_FABRIC_SYNCER_PEER",
        "MESH_FABRIC_SYNCER_PEER_RELAY_D",
        "MESH_FABRIC_SYNCER_PEER_RELAY_C",
        "MESH_FABRIC_SYNCER_PEER_RELAY_M",
    ):
        peer = os.environ.get(name, "").strip()
        if peer:
            ids.add(peer)
    return {peer for peer in ids if peer.startswith("12")}


def bootstrap_addrs() -> list[str]:
    return [
        addr.strip()
        for addr in os.environ.get("MESH_FABRIC_BOOTSTRAP", "").split(",")
        if addr.strip()
    ]


class _ReplyWaiters:
    """Hand RPC replies to the waiting stub so the pump cannot swallow them."""

    def __init__(self) -> None:
        self._items: list[tuple] = []
        self._lock = threading.Lock()

    def register(self, predicate, expect_peer: str | None = None):
        box: list[Envelope] = []
        event = threading.Event()
        with self._lock:
            self._items.append((predicate, box, event, expect_peer))
        return box, event

    def unregister(self, event: threading.Event) -> None:
        with self._lock:
            self._items = [item for item in self._items if item[2] is not event]

    def offer(self, envelope: Envelope) -> bool:
        with self._lock:
            for predicate, box, event, _peer in self._items:
                try:
                    matched = bool(predicate(envelope))
                except Exception:
                    continue
                if matched:
                    box.append(envelope)
                    event.set()
                    return True
        return False

    def invalidate_peer(self, peer: str) -> int:
        """Wake (reply-less) every waiter fenced to ``peer``.

        Used when that peer's incarnation or connection epoch advanced:
        the request the waiter sent may have died with the old
        incarnation, so the caller must retry instead of sleeping out its
        timeout. wait() sees a set event with an empty box and returns
        None (the retryable outcome).
        """
        woken = 0
        with self._lock:
            items = list(self._items)
        for _, box, event, expect in items:
            if expect == peer and not box:
                event.set()
                woken += 1
        return woken

    def invalidate_all(self) -> None:
        """Wake every pending waiter WITHOUT a reply.

        Used on a sidecar boot change: wait() re-checks its session epoch
        on wakeup and aborts, so the caller retries idempotently instead
        of sleeping out its full timeout against a dead session.
        """
        with self._lock:
            items = list(self._items)
        for _, _, event, _peer in items:
            event.set()


def cid_of(payload: bytes) -> str:
    return "blake2b:" + hashlib.blake2b(payload, digest_size=32).hexdigest()


def require_fenced() -> bool:
    return os.environ.get("MESH_FABRIC_REQUIRE_FENCED", "0") == "1"


class _IncarnationGate:
    """Per-source-peer responder-incarnation fencing (B3+ P0 fix).

    Every fenced frame carries the sending Python process's
    (serving_uuid, start_ts). Per peer, the NEWEST start_ts observed is
    adopted; frames from an older incarnation of the same peer are
    rejected — that is exactly the delayed old-incarnation reply that
    used to be indistinguishable (same peer id, same boot_id, same
    idempotency key) and could mark a dead session READY. Legacy frames
    with no identity are counted (``fabric_reply_unfenced``) and rejected
    only under MESH_FABRIC_REQUIRE_FENCED=1 so mixed-build fleets keep
    working during the rollout.
    """

    def __init__(self, metrics: dict | None = None) -> None:
        self._lock = threading.Lock()
        self._adopted: dict[str, tuple[float, str]] = {}
        self.metrics = metrics if metrics is not None else defaultdict(int)

    def admit(self, envelope: Envelope) -> tuple[bool, str | None]:
        """(accept, changed_peer). ``changed_peer`` is set when this frame
        proves the peer's Python process RESTARTED (new incarnation
        adopted over a previously known one): the caller must purge that
        peer's queued frames and fail its fenced waiters."""
        if not envelope.serving_uuid:
            self.metrics["fabric_reply_unfenced"] += 1
            return (not require_fenced(), None)
        peer = envelope.src_peer
        with self._lock:
            ts, uid = self._adopted.get(peer, (0.0, ""))
            if envelope.serving_uuid == uid:
                if envelope.serving_ts > ts:
                    self._adopted[peer] = (envelope.serving_ts, uid)
                return (True, None)
            if envelope.serving_ts >= ts:
                self._adopted[peer] = (
                    envelope.serving_ts,
                    envelope.serving_uuid,
                )
                changed = peer if uid else None
                if changed:
                    self.metrics["fabric_incarnation_changes"] += 1
                return (True, changed)
        self.metrics["fabric_reply_stale_incarnation"] += 1
        return (False, None)

    def adopted(self, peer: str) -> str:
        with self._lock:
            return self._adopted.get(peer, (0.0, ""))[1]


class Bus:
    peer_id: str
    identity: NodeIdentity

    def send(self, envelope: Envelope) -> None:
        raise NotImplementedError

    def publish(self, envelope: Envelope) -> None:
        raise NotImplementedError

    def recv(self, plane: Plane | None = None) -> Envelope | None:
        raise NotImplementedError

    def drain(self) -> int:
        return 0

    def put(self, payload: bytes) -> str:
        raise NotImplementedError

    def get(
        self,
        cid: str,
        peer: str | None = None,
        *,
        channel: str | None = None,
        owner: int | None = None,
    ) -> bytes:
        raise NotImplementedError

    def push(
        self,
        peer: str,
        cid: str,
        payload: bytes,
        *,
        channel: str | None = None,
        owner: int | None = None,
        timeout: float | None = None,
    ) -> None:
        raise NotImplementedError

    def preferred_syncer(self) -> str:
        raise NotImplementedError

    @property
    def session_epoch(self) -> int:
        """Bumps when the transport session dies (sidecar boot change).

        The in-process bus has no transport to lose; SidecarBus overrides.
        """
        return 0

    def rpc(self, envelope: Envelope, *, timeout: float, channel: str | None = None):
        """Unicast control RPC. Default: gossip send + wait (tests)."""
        from mesh.runtime.fabric.protocol import Kind

        sent_epoch = self.session_epoch
        self.send(envelope)
        kind = envelope.kind
        if kind in (Kind.JOIN, Kind.DISCOVER, Kind.VIEW, Kind.LEAVE):
            expect_kind = Kind.VIEW
        else:
            expect_kind = Kind.RESULT
        key = envelope.idempotency_key
        return self.wait(
            lambda e, exp=expect_kind, k=key: e.kind is exp
            and (not k or e.idempotency_key == k),
            timeout_s=timeout,
            poll_s=0.005,
            expect_peer=envelope.dst_peer or None,
            nonce=key or None,
            session_epoch=sent_epoch,
        )

    def requeue(self, envelope: Envelope) -> None:
        raise NotImplementedError

    def requeue_back(self, envelope: Envelope) -> None:
        """Return an envelope to the BACK of its queue (rotation).

        Default falls back to requeue() for buses without ordered
        queues. SidecarBus overrides: the wait() loop MUST rotate.
        """
        self.requeue(envelope)

    def wait(
        self,
        predicate,
        *,
        timeout_s: float,
        poll_s: float = 0.01,
        expect_peer: str | None = None,
        nonce: str | None = None,
        session_epoch: int | None = None,
    ) -> Envelope | None:
        """Wait for a matching envelope, with reply fencing (B3+).

        `expect_peer` / `nonce` reject look-alike replies from the wrong
        source or request; `session_epoch` (the value of
        ``bus.session_epoch`` captured at send time) aborts the wait as
        soon as the transport session dies, so an old-session reply can
        never mark a new session ready and the caller retries
        idempotently instead of sleeping out its timeout.
        """
        if expect_peer or nonce:
            base = predicate

            def predicate(env, _base=base, _peer=expect_peer, _nonce=nonce):
                if _peer and env.src_peer != _peer:
                    return False
                if _nonce and env.idempotency_key != _nonce:
                    return False
                return bool(_base(env))

        def _fenced_out() -> bool:
            return (
                session_epoch is not None
                and self.session_epoch != session_epoch
            )

        waiters = getattr(self, "_waiters", None)
        if waiters is None:
            self._waiters = _ReplyWaiters()
            waiters = self._waiters
        box, event = waiters.register(predicate, expect_peer=expect_peer)
        deadline = time.monotonic() + float(timeout_s)
        try:
            while time.monotonic() < deadline:
                if _fenced_out():
                    return None
                self.drain()
                if event.is_set():
                    if _fenced_out():
                        return None
                    return box[0] if box else None
                # Batch-rotate (ae93): one-envelope-per-5ms rotation
                # walked a shared-daemon junk ring far too slowly; drain
                # up to 64 per cycle so a bounded ring is fully scanned
                # in well under a second.
                for _ in range(64):
                    env = self.recv()
                    if event.is_set():
                        if _fenced_out():
                            return None
                        return box[0] if box else None
                    if env is None:
                        break
                    self.requeue_back(env)
                remaining = deadline - time.monotonic()
                event.wait(timeout=min(poll_s, max(0.0, remaining)))
            if _fenced_out():
                return None
            return box[0] if box else None
        finally:
            waiters.unregister(event)


class InProcessBus(Bus):
    """Shared-memory bus + CAS. Used by tests and same-host pumps."""

    def __init__(
        self,
        fabric: InProcessFabric,
        endpoint: PeerEndpoint,
        *,
        blobs: dict | None = None,
        blob_lock: threading.Lock | None = None,
    ) -> None:
        self.fabric = fabric
        self.endpoint = endpoint
        self.identity = endpoint.identity
        self.peer_id = endpoint.peer_id
        self._blobs = blobs if blobs is not None else {}
        self._blob_lock = blob_lock or threading.Lock()
        self._waiters = _ReplyWaiters()
        self._gate = _IncarnationGate()

    def send(self, envelope: Envelope) -> None:
        self.endpoint.send(stamp_identity(envelope))

    def publish(self, envelope: Envelope) -> None:
        self.endpoint.publish(stamp_identity(envelope))

    def recv(self, plane: Plane | None = None) -> Envelope | None:
        while True:
            env = (
                self.endpoint.recv_preferred()
                if plane is None
                else self.endpoint.recv(plane)
            )
            if env is None:
                return None
            ok, changed = self._gate.admit(env)
            if changed:
                self._waiters.invalidate_peer(changed)
            if not ok:
                continue
            if self._waiters.offer(env):
                continue
            return env

    def put(self, payload: bytes) -> str:
        cid = cid_of(payload)
        with self._blob_lock:
            self._blobs.setdefault(self.peer_id, {})[cid] = payload
        return cid

    def get(
        self,
        cid: str,
        peer: str | None = None,
        *,
        channel: str | None = None,
        owner: int | None = None,
    ) -> bytes:
        with self._blob_lock:
            local = self._blobs.get(self.peer_id, {})
            if cid in local:
                return local[cid]
            if peer:
                remote = self._blobs.get(peer, {})
                if cid in remote:
                    return remote[cid]
            for store in self._blobs.values():
                if cid in store:
                    return store[cid]
        raise KeyError(cid)

    def push(
        self,
        peer: str,
        cid: str,
        payload: bytes,
        *,
        channel: str | None = None,
        owner: int | None = None,
        timeout: float | None = None,
    ) -> None:
        if cid_of(payload) != cid:
            raise ValueError("push cid does not match payload")
        with self._blob_lock:
            self._blobs.setdefault(peer, {})[cid] = payload

    def requeue(self, envelope: Envelope) -> None:
        self.endpoint._inbox.planes[envelope.plane].appendleft(envelope)

    def preferred_syncer(self) -> str:
        pinned = os.environ.get("MESH_FABRIC_SYNCER_PEER", "").strip()
        if pinned:
            return pinned
        found = self.fabric.preferred_syncer(self.peer_id)
        if not found:
            raise RuntimeError("no syncer attached to the in-process fabric")
        return found


_LOG_MAX_BYTES = 64 * 1024 * 1024


def _mux_dir(ctl: str) -> str:
    override = os.environ.get("MESH_FABRIC_MUX_DIR", "").strip()
    if override:
        return override
    digest = hashlib.sha1((ctl or "default").encode()).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), f"mesh-fabric-mux-{digest}")


class _SidecarMux:
    """One drain per sidecar, shared across the eight torchrun ranks.

    GET /messages is destructive. An in-process waiter table is not enough:
    each rank is its own process, so a per-process drain steals Register
    and Health replies. The first locker copies sidecar messages into a
    jsonl log; every process then reads from its own offset.
    """

    def __init__(self, sidecar: Sidecar) -> None:
        self.sidecar = sidecar
        self.waiters = _ReplyWaiters()
        # BOUNDED (ae93 ack-latency): all 8 ranks share one daemon peer
        # id, so every rank's mux accepts every OTHER rank's replies too
        # -- envelopes no local waiter will ever claim. Unbounded, they
        # accumulated for the whole run and the wait() rotation walked
        # thousands of junk envelopes per match (~minutes per deliver
        # ack, growing). Drop-oldest is safe: RPCs retransmit and
        # mailbox semantics are idempotent; an unclaimed reply older
        # than the ring is dead weight by definition.
        self.inbox: dict[Plane, deque] = defaultdict(
            lambda: deque(
                maxlen=int(
                    os.environ.get("MESH_FABRIC_INBOX_MAXLEN", "2048")
                    or 2048
                )
            )
        )
        self.lock = threading.Lock()
        self.peer_id = sidecar.peer_id() or ""
        self._dir = _mux_dir(getattr(sidecar, "ctl", "") or "default")
        self._log_path = os.path.join(self._dir, "log.jsonl")
        self._lock_path = os.path.join(self._dir, "lock")
        self._offset: int | None = None
        self._epoch = 0
        # Self-heal state (B3): the daemon's boot id, this process's
        # session epoch (bumps on every observed boot change), the desired
        # topic registries replayed after a daemon restart, and a VISIBLE
        # transport state so a dead sidecar can never masquerade as an
        # idle one.
        self.boot_id: str | None = None
        self.session_epoch = 0
        self._boot_lock = threading.Lock()
        self.dynamic_topics: set[str] = set()
        self._topics_lock = threading.Lock()
        # Dynamic topics are ALSO persisted to a per-daemon shared file:
        # only the flock leader replays after a sidecar restart, and a
        # topic desired by a NON-leader rank must survive into the
        # leader's replay set (B3+ P1 fix — process-local registries lost
        # nonleader topics).
        self._topics_path = os.path.join(self._dir, "topics.list")
        self._topics_lock_path = os.path.join(self._dir, "topics.lock")
        self.transport_ok: bool | None = None
        self.transport_metrics: dict[str, int] = defaultdict(int)
        self._transport_lock = threading.Lock()
        # Responder-incarnation fencing + per-peer connection epochs from
        # the daemon (/status connection_epochs). Metrics land in
        # transport_metrics so /status-style dumps show them.
        self.gate = _IncarnationGate(self.transport_metrics)
        self.peer_epochs: dict[str, int] = {}
        self._peer_epoch_lock = threading.Lock()
        # Silent subscribe failure = replies never deliverable to this
        # process = every RPC times out with no diagnostic (the 2026-08-21
        # register-death class; the relay syncer had the identical bug).
        # The ctl port serializes badly under the 8-rank startup stampede,
        # so retry with backoff and fail LOUDLY if a topic cannot be
        # established.
        import time as _time
        # SYNCERS subscribe only the planes they serve (ae39/ae40: relay_d
        # flood-forwarding every plane hit Send Queue full and the owner
        # relay went silent). This mux used to subscribe ALL planes
        # unconditionally, silently overriding syncer_subscribe_planes --
        # measured on ae89/relay_c: a third of the 101 msg/s inbound was
        # collective-plane csrda gossip the owner home never serves, and
        # the strict-priority dispatch then starved the EXPERT plane
        # (evidence + polls) behind it. Trainers still take every plane:
        # their replies can arrive on any of them.
        _planes: tuple = tuple(Plane)
        if os.environ.get("MESH_NODE_ROLE", "").strip().lower() == "syncer":
            from mesh.runtime.fabric.planes import syncer_subscribe_planes

            _planes = syncer_subscribe_planes()
        self.static_topics: tuple[str, ...] = tuple(
            plane.topic for plane in _planes
        )
        for topic in self.static_topics:
            _last: Exception | None = None
            for _try in range(20):
                try:
                    sidecar.subscribe(topic)
                    _last = None
                    break
                except SidecarError as exc:
                    _last = exc
                    _time.sleep(0.25 + 0.25 * _try)
            if _last is not None:
                raise SidecarError(
                    f"subscribe {topic} failed after retries: {_last!r}"
                )

    # ---- self-heal state (B3) ------------------------------------------

    def ensure_topic(self, topic: str) -> None:
        """Subscribe AND register for replay after a daemon restart.

        Registration happens first so a transient subscribe failure still
        leaves the topic desired: the recovery coordinator (or the
        daemon's own topic reconciler) finishes the job.
        """
        with self._topics_lock:
            self.dynamic_topics.add(topic)
        self._persist_topic(topic)
        self.sidecar.subscribe(topic)

    def _persist_topic(self, topic: str) -> None:
        try:
            os.makedirs(self._dir, exist_ok=True)
            with open(self._topics_lock_path, "a+b") as lockf:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
                try:
                    known: set[str] = set()
                    try:
                        with open(self._topics_path, encoding="utf-8") as fh:
                            known = {ln.strip() for ln in fh if ln.strip()}
                    except OSError:
                        pass
                    if topic not in known:
                        with open(self._topics_path, "a", encoding="utf-8") as fh:
                            fh.write(topic + "\n")
                finally:
                    fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
        except OSError as exc:  # pragma: no cover - disk trouble is nonfatal
            logger.warning("topic persist %s failed: %s", topic, exc)

    def _shared_topics(self) -> set[str]:
        try:
            with open(self._topics_path, encoding="utf-8") as fh:
                return {ln.strip() for ln in fh if ln.strip()}
        except OSError:
            return set()

    def all_topics(self) -> list[str]:
        with self._topics_lock:
            dynamic = set(self.dynamic_topics)
        dynamic |= self._shared_topics()
        return list(self.static_topics) + sorted(dynamic)

    def observe_boot_id(self, boot_id: str) -> bool:
        """Record the daemon's boot id; True when it CHANGED.

        A change means the daemon restarted: its gossipsub subscriptions
        and desired-peer registry are gone. Every pending waiter is woken
        (they abort via session-epoch fencing) and the session epoch bumps
        so stale replies can never satisfy new requests.
        """
        if not boot_id:
            return False
        with self._boot_lock:
            prev = self.boot_id
            self.boot_id = boot_id
            if prev is None or prev == boot_id:
                return False
            self.session_epoch += 1
            epoch = self.session_epoch
        logger.warning(
            "sidecar boot change %s -> %s; session epoch now %d, "
            "invalidating pending waiters",
            (prev or "")[:12],
            boot_id[:12],
            epoch,
        )
        with self._transport_lock:
            self.transport_metrics["boot_changes"] += 1
        self.waiters.invalidate_all()
        return True

    def observe_peer_epochs(self, epochs: dict) -> list[str]:
        """Record daemon-reported per-peer connection epochs; return the
        peers whose epoch ADVANCED past a previously seen value.

        An advance means that relay's connection was re-established: any
        reply of its queued before the cut may answer a request the old
        session lost, so the caller purges that peer's queue and fails
        its fenced waiters (they retry idempotently). First observation
        primes silently."""
        advanced: list[str] = []
        with self._peer_epoch_lock:
            for peer, raw in (epochs or {}).items():
                try:
                    epoch = int(raw)
                except (TypeError, ValueError):
                    continue
                prev = self.peer_epochs.get(peer)
                self.peer_epochs[peer] = epoch
                if prev is not None and epoch > prev:
                    advanced.append(peer)
        for peer in advanced:
            with self._transport_lock:
                self.transport_metrics["peer_epoch_advances"] += 1
            self.purge_peer(peer)
            woken = self.waiters.invalidate_peer(peer)
            logger.warning(
                "peer %s connection epoch advanced; purged queue, woke %d "
                "fenced waiters",
                peer[-12:],
                woken,
            )
        return advanced

    def purge_peer(self, peer: str) -> int:
        """Drop queued envelopes from ``peer`` (stale-session residue)."""
        dropped = 0
        with self.lock:
            for plane, queue in self.inbox.items():
                kept = [env for env in queue if env.src_peer != peer]
                dropped += len(queue) - len(kept)
                queue.clear()
                queue.extend(kept)
        if dropped:
            with self._transport_lock:
                self.transport_metrics["stale_peer_frames_purged"] += dropped
        return dropped

    def replay_topics(self) -> int:
        """Re-subscribe every static and dynamic topic; count successes."""
        replayed = 0
        for topic in self.all_topics():
            try:
                self.sidecar.subscribe(topic)
                replayed += 1
            except SidecarError as exc:
                logger.warning("topic replay %s failed: %s", topic, exc)
        return replayed

    @property
    def transport_state(self) -> str:
        ok = self.transport_ok
        if ok is None:
            return "UNKNOWN"
        return "CONNECTED" if ok else "DISCONNECTED"

    def note_transport_error(self, context: str, exc: Exception) -> None:
        with self._transport_lock:
            self.transport_metrics["transport_errors"] += 1
            went_down = self.transport_ok is not False
            self.transport_ok = False
            if went_down:
                self.transport_metrics["disconnects"] += 1
        if went_down:
            # Log ONCE per outage: transport death must be visible, but a
            # 500 Hz drain loop must not turn it into a log flood.
            logger.error(
                "fabric transport DISCONNECTED (%s): %s", context, exc
            )

    def note_transport_ok(self) -> None:
        with self._transport_lock:
            was_down = self.transport_ok is False
            self.transport_ok = True
            if was_down:
                self.transport_metrics["reconnects"] += 1
        if was_down:
            logger.warning("fabric transport reconnected")

    def _init_offset(self, log) -> None:
        if self._offset is not None:
            return
        # Trainers (8 processes) start at 0 so a late rank still sees
        # lines a sibling already pulled off GET /messages. The syncer
        # is one process: replaying a leftover log after restart makes
        # pump() handle stale Contribute envelopes and hang on fetches
        # to trainers that are gone (relay_c went silent for 12 minutes).
        if os.environ.get("MESH_NODE_ROLE", "").strip().lower() == "syncer":
            log.seek(0, os.SEEK_END)
            self._offset = log.tell()
            return
        self._offset = 0

    def _rotate_if_new_generation(self, log) -> None:
        gen = os.environ.get("MESH_FLEET_GENERATION", "").strip()
        gen_path = os.path.join(self._dir, "generation")
        old = ""
        try:
            with open(gen_path, encoding="utf-8") as handle:
                old = handle.read().strip()
        except OSError:
            old = ""
        if gen and old != gen:
            log.seek(0)
            log.truncate()
            self._offset = 0
            with open(gen_path, "w", encoding="utf-8") as handle:
                handle.write(gen)
            self._bump_epoch()
            return
        log.seek(0, os.SEEK_END)
        if log.tell() > _LOG_MAX_BYTES:
            log.seek(0)
            log.truncate()
            self._offset = 0
            self._bump_epoch()

    def _epoch_path(self) -> str:
        return os.path.join(self._dir, "epoch")

    def _bump_epoch(self) -> None:
        path = self._epoch_path()
        try:
            with open(path, encoding="utf-8") as handle:
                epoch = int(handle.read().strip() or "0") + 1
        except (OSError, ValueError):
            epoch = 1
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(str(epoch))
        self._epoch = epoch

    def _follow_epoch(self) -> None:
        """Reset the read cursor when a sibling truncated the shared log.

        In-place truncate left other ranks' offsets past EOF; they then
        never saw Register/Fetch replies and the WAN path died at 300s.
        """
        try:
            with open(self._epoch_path(), encoding="utf-8") as handle:
                epoch = int(handle.read().strip() or "0")
        except (OSError, ValueError):
            epoch = 0
        if epoch != self._epoch:
            self._offset = 0
            self._epoch = epoch

    def _pull_messages(self) -> list:
        """GET /messages for every plane. Called OUTSIDE all shared locks.

        Failures are NOT silent empty reads: they flip the mux to a
        visible DISCONNECTED state (logged once, counted) so a dead
        transport can no longer look like an idle one.
        """
        pulled: list = []
        is_syncer = (
            os.environ.get("MESH_NODE_ROLE", "").strip().lower() == "syncer"
        )
        wait_ms = 0
        if is_syncer:
            # When control RPC is on request-response, idle
            # wait is GET /rpc_inbox. Gossip long-poll here
            # would add a second 1s stall in front of JOIN.
            if os.environ.get("MESH_FABRIC_RPC_RR", "0") != "1":
                wait_ms = int(
                    os.environ.get("MESH_FABRIC_MESSAGES_WAIT_MS", "1000")
                    or 0
                )
        errors = 0
        successes = 0
        try:
            if is_syncer and wait_ms > 0:
                # One long-poll across every subscribed topic so
                # the syncer is not 6× GET /messages at 500 Hz.
                pulled.extend(self.sidecar.messages(None, wait_ms=wait_ms))
                successes += 1
            else:
                last_exc: Exception | None = None
                for plane in Plane:
                    try:
                        pulled.extend(self.sidecar.messages(plane.topic))
                        successes += 1
                    except SidecarError as exc:
                        errors += 1
                        last_exc = exc
                if errors and not successes and last_exc is not None:
                    raise last_exc
        except SidecarError as exc:
            self.note_transport_error("messages", exc)
            return pulled
        if successes:
            self.note_transport_ok()
        return pulled

    def drain(self) -> int:
        os.makedirs(self._dir, exist_ok=True)
        # Sidecar HTTP happens BEFORE any shared lock is taken (B3): the
        # old shape held this mux's lock plus the cross-process flock
        # through a network timeout, wedging every sibling thread and
        # rank. GET /messages is destructive, so concurrent pullers get
        # disjoint batches; each batch is appended exactly once under the
        # flock below (gossip carries no ordering guarantee anyway).
        pulled = self._pull_messages()
        chunk = b""
        with self.lock:
            with open(self._lock_path, "a+b") as lockf:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
                try:
                    with open(self._log_path, "a+b") as log:
                        self._rotate_if_new_generation(log)
                        self._follow_epoch()
                        self._init_offset(log)
                        if pulled:
                            log.seek(0, os.SEEK_END)
                            for raw in pulled:
                                log.write(
                                    json.dumps(raw, separators=(",", ":")).encode()
                                    + b"\n"
                                )
                            log.flush()
                        log.seek(self._offset)
                        chunk = log.read()
                        self._offset = log.tell()
                finally:
                    fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
            n = 0
            for line in chunk.splitlines():
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    env = Envelope.from_gossip(raw)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    continue
                if env.dst_peer not in ("", "*", "broadcast", self.peer_id):
                    continue
                ok, changed = self.gate.admit(env)
                if changed:
                    # The peer's Python process restarted: everything it
                    # queued before this frame is old-incarnation residue.
                    for plane, queue in self.inbox.items():
                        kept = [
                            e
                            for e in queue
                            if e.src_peer != changed
                            or e.serving_uuid == env.serving_uuid
                        ]
                        self.transport_metrics[
                            "stale_peer_frames_purged"
                        ] += len(queue) - len(kept)
                        queue.clear()
                        queue.extend(kept)
                    self.waiters.invalidate_peer(changed)
                if not ok:
                    continue
                if self.waiters.offer(env):
                    n += 1
                    continue
                self.inbox[env.plane].append(env)
                n += 1
        return n


_MUXES: dict[str, _SidecarMux] = {}
_MUXES_LOCK = threading.Lock()


def _mux_for(sidecar: Sidecar) -> _SidecarMux:
    key = getattr(sidecar, "ctl", "") or id(sidecar)
    with _MUXES_LOCK:
        mux = _MUXES.get(str(key))
        if mux is None:
            mux = _SidecarMux(sidecar)
            _MUXES[str(key)] = mux
        return mux


def _prune_trainer_edges(sidecar: Sidecar, self_peer: str) -> None:
    """Drop trainer-trainer edges; keep only plane-home peers meshed."""
    allowed = relay_peer_ids()
    if not allowed:
        return
    try:
        live = list(sidecar.peers() or ())
    except Exception:
        return
    for info in live:
        peer = str(info.get("peer") or "").strip()
        if not peer or peer in allowed or peer == self_peer:
            continue
        try:
            sidecar.disconnect(peer)
            logger.info("pruned trainer-trainer peer %s", peer)
        except Exception as exc:  # noqa: BLE001
            logger.warning("prune %s failed: %s", peer, exc)


class _RecoveryCoordinator:
    """ONE recovery owner per local daemon (B3).

    Every rank process runs the cheap part — a low-frequency GET /status
    that keeps its OWN session epoch and waiters correct — but the
    daemon-level actions (topic replay, bootstrap peer re-ensure, trainer
    edge pruning) run only in the process holding
    ``<mux_dir>/coordinator.lock``. This replaces the per-object 15 s
    keep loops that let eight ranks stampede one sidecar with blind
    connect/prune cycles that never verified establishment.
    """

    def __init__(self, mux: _SidecarMux) -> None:
        self.mux = mux
        self._lock_path = os.path.join(mux._dir, "coordinator.lock")
        self._lock_fd: int | None = None
        self._primed = False
        self._no_status_logged = False
        self._last_prune = 0.0
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._trainer = (
            os.environ.get("MESH_NODE_ROLE", "").strip().lower() == "trainer"
        )

    @property
    def leader(self) -> bool:
        return self._lock_fd is not None

    def start(self) -> None:
        with self._start_lock:
            if self._thread is not None:
                return
            self._thread = _mesh_threads.Thread(
                target=self._loop,
                name="fabric-recovery",
                daemon=True,
            )
            self._thread.start()

    def _loop(self) -> None:
        poll = float(os.environ.get("MESH_FABRIC_RECOVERY_POLL_S", "5") or 5)
        while True:
            try:
                self.cycle()
            except Exception:
                logger.exception("fabric recovery cycle failed")
            # Jitter keeps eight ranks' status probes from phase-locking.
            time.sleep(max(1.0, poll) * (0.8 + 0.4 * random.random()))

    def _try_lead(self) -> None:
        if self._lock_fd is not None:
            return
        fd = None
        try:
            os.makedirs(self.mux._dir, exist_ok=True)
            fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if fd is not None:
                os.close(fd)
            return
        # Held for process lifetime; the kernel releases it on death so a
        # crashed leader is replaced on a survivor's next cycle.
        self._lock_fd = fd
        logger.info(
            "fabric recovery leadership acquired (pid %d)", os.getpid()
        )

    def cycle(self) -> None:
        """One reconcile pass. Public so tests can drive it directly."""
        self._try_lead()
        try:
            status = self.mux.sidecar.status()
        except SidecarError as exc:
            if "-> 404" in str(exc):
                self._legacy_probe()
                return
            self.mux.note_transport_error("status", exc)
            return
        if status.get("ok") is False:
            # Daemon HTTP up but the swarm loop is wedged: that is an
            # outage, not idleness.
            self.mux.note_transport_error(
                "status", RuntimeError(str(status.get("error") or status))
            )
            return
        self.mux.note_transport_ok()
        changed = self.mux.observe_boot_id(str(status.get("boot_id") or ""))
        # Per-peer connection epochs come from the daemon's desired-peer
        # registry (reconcile.rs). Every rank watches: waiter fencing is
        # per-process, not leader-only.
        epochs = status.get("connection_epochs")
        if isinstance(epochs, dict):
            self.mux.observe_peer_epochs(epochs)
        if not self.leader:
            return
        if changed or not self._primed:
            self._recover(reason="boot-change" if changed else "startup")
            self._primed = True
        else:
            self._verify(status)

    def _legacy_probe(self) -> None:
        """Old daemon without /status: liveness only, no boot detection."""
        if not self._no_status_logged:
            self._no_status_logged = True
            logger.warning(
                "sidecar has no /status (pre-B3 daemon); recovery "
                "coordinator degrades to /health liveness only"
            )
        try:
            self.mux.sidecar.health()
            self.mux.note_transport_ok()
        except SidecarError as exc:
            self.mux.note_transport_error("health", exc)

    def _ensure_bootstrap(self, addr: str) -> bool:
        try:
            self.mux.sidecar.ensure_peer(
                addr, required=True, extra=self._trainer
            )
            return True
        except SidecarTerminalError as exc:
            logger.error("bootstrap %s is a config fault: %s", addr, exc)
        except SidecarError as exc:
            logger.warning("bootstrap ensure %s failed: %s", addr, exc)
        return False

    def _recover(self, *, reason: str) -> None:
        replayed = self.mux.replay_topics()
        ensured = sum(
            1 for addr in bootstrap_addrs() if self._ensure_bootstrap(addr)
        )
        logger.warning(
            "fabric recovery (%s): topics_replayed=%d peers_ensured=%d "
            "session_epoch=%d",
            reason,
            replayed,
            ensured,
            self.mux.session_epoch,
        )
        self._maybe_prune(force=True)

    def _verify(self, status: dict) -> None:
        """Continuous reconcile against the daemon's own desired state."""
        known = status.get("desired_topics")
        if isinstance(known, list):
            known_set = set(known)
            for topic in self.mux.all_topics():
                if topic in known_set:
                    continue
                try:
                    self.mux.sidecar.subscribe(topic)
                    logger.warning("re-subscribed dropped topic %s", topic)
                except SidecarError as exc:
                    logger.warning("re-subscribe %s failed: %s", topic, exc)
        peers = status.get("desired_peers")
        if isinstance(peers, dict):
            for addr in bootstrap_addrs():
                if "/p2p/" not in addr:
                    continue
                pid = addr.rsplit("/p2p/", 1)[-1].strip()
                if pid and pid not in peers:
                    if self._ensure_bootstrap(addr):
                        logger.warning(
                            "re-ensured missing bootstrap peer %s", addr
                        )
        self._maybe_prune(force=False)

    def _maybe_prune(self, *, force: bool) -> None:
        if not self._trainer:
            return
        if os.environ.get("MESH_FABRIC_PRUNE_TRAINER_PEERS", "1") != "1":
            return
        keep_s = float(os.environ.get("MESH_FABRIC_PEER_KEEP_S", "15") or 15)
        now = time.monotonic()
        if not force and now - self._last_prune < keep_s:
            return
        self._last_prune = now
        _prune_trainer_edges(self.mux.sidecar, self.mux.peer_id)


def _start_recovery_coordinator(mux: _SidecarMux) -> _RecoveryCoordinator:
    with _MUXES_LOCK:
        coordinator = getattr(mux, "_coordinator", None)
        if coordinator is None:
            coordinator = _RecoveryCoordinator(mux)
            mux._coordinator = coordinator
    coordinator.start()
    return coordinator


class SidecarBus(Bus):
    """Production bus: localhost sidecar, libp2p TCP on the wire."""

    def __init__(
        self,
        identity: NodeIdentity,
        sidecar: Sidecar,
        *,
        syncer_peer: str | None = None,
    ) -> None:
        self.identity = identity
        self.sidecar = sidecar
        self._mux = _mux_for(sidecar)
        self.peer_id = self._mux.peer_id or identity.peer_id
        self._syncer_peer = syncer_peer or os.environ.get(
            "MESH_FABRIC_SYNCER_PEER", ""
        ).strip()
        self._waiters = self._mux.waiters

    @classmethod
    def from_env(cls, identity: NodeIdentity) -> "SidecarBus":
        ctl = os.environ.get("MESH_PX_CTL", "http://127.0.0.1:4101")
        bus = cls(identity, Sidecar(ctl))
        # Trainers must be able to push to every plane home, not just
        # the pxp2p --bootstrap peer. Ensure is idempotent. Syncers
        # must NOT prune trainer edges — those are the inbound mesh.
        if os.environ.get("MESH_NODE_ROLE", "").strip().lower() == "trainer":
            bus.bootstrap_once_per_daemon()
        else:
            for addr in bootstrap_addrs():
                try:
                    bus.ensure_peer(addr)
                except Exception:
                    pass
        # ONE recovery coordinator per local daemon replaces the old
        # per-rank 15 s keep loops (B3).
        bus.start_recovery()
        return bus

    def bootstrap_once_per_daemon(self) -> None:
        """Run the bootstrap connect+prune pass in ONE rank per daemon.

        Eight ranks used to call keep_relay_peers() concurrently at
        startup — eight blind connect/prune stampedes that reset the
        daemon's dial backoff (B3+ P1 fix). The flock winner does the
        pass and writes a ready marker keyed by the daemon's boot_id;
        siblings wait for it and fall back to doing the pass themselves
        only if the winner never finishes (crashed mid-pass).
        """
        mux_dir = self._mux._dir
        os.makedirs(mux_dir, exist_ok=True)
        marker = os.path.join(mux_dir, "bootstrap.ready")
        boot = ""
        try:
            boot = self.sidecar.boot_id()
        except Exception:  # noqa: BLE001 - marker degrades to mtime freshness
            boot = ""

        def _marker_fresh() -> bool:
            try:
                with open(marker, encoding="utf-8") as fh:
                    content = fh.read().strip()
                if boot:
                    return content == boot
                return (time.time() - os.path.getmtime(marker)) < 600.0
            except OSError:
                return False

        if _marker_fresh():
            return
        lock_path = os.path.join(mux_dir, "bootstrap.lock")
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                # A sibling is running the pass; wait for its marker.
                deadline = time.monotonic() + float(
                    os.environ.get("MESH_FABRIC_BOOTSTRAP_WAIT_S", "20")
                    or 20
                )
                while time.monotonic() < deadline:
                    if _marker_fresh():
                        return
                    time.sleep(0.25)
                # Winner never finished: fail open, do it ourselves. The
                # daemon-side dial registry dedups the actual dials.
                logger.warning(
                    "bootstrap ready marker never appeared; running the "
                    "pass in this rank as fallback"
                )
                self.keep_relay_peers()
                return
            if _marker_fresh():
                return
            self.keep_relay_peers()
            tmp = marker + f".tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(boot)
            os.replace(tmp, marker)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)

    def keep_relay_peers(self) -> None:
        """Ensure plane homes are desired peers; drop trainer-trainer edges.

        One-shot daemon-level reconcile. The recovery coordinator repeats
        it after sidecar restarts; nothing loops per rank anymore.
        """
        if os.environ.get("MESH_NODE_ROLE", "").strip().lower() != "trainer":
            return
        for addr in bootstrap_addrs():
            try:
                self.ensure_peer(addr, extra=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("plane-home ensure %s failed: %s", addr, exc)
        if os.environ.get("MESH_FABRIC_PRUNE_TRAINER_PEERS", "1") != "1":
            return
        _prune_trainer_edges(self.sidecar, self.peer_id)

    def start_recovery(self) -> None:
        if os.environ.get("MESH_FABRIC_RECOVERY", "1") != "1":
            return
        _start_recovery_coordinator(self._mux)

    def ensure_peer(
        self, addr: str, *, required: bool = True, extra: bool = False
    ) -> dict:
        """Register a peer in the sidecar's desired-peer registry."""
        return self.sidecar.ensure_peer(addr, required=required, extra=extra)

    def ensure_topic(self, topic: str) -> None:
        """Subscribe a dynamic topic and keep it replayed across sidecar
        restarts (heartbeat topics, run-scoped channels)."""
        self._mux.ensure_topic(topic)

    @property
    def session_epoch(self) -> int:
        return self._mux.session_epoch

    @property
    def boot_id(self) -> str:
        return self._mux.boot_id or ""

    @property
    def transport_state(self) -> str:
        return self._mux.transport_state

    @property
    def transport_metrics(self) -> dict:
        return dict(self._mux.transport_metrics)

    def drain(self) -> int:
        return self._mux.drain()

    def rpc(self, envelope: Envelope, *, timeout: float, channel: str | None = None):
        """Control unicast over the sidecar request-response lane.

        The reply is fenced in the PRODUCTION path (B3+ P0 fix): nonce
        echo, source peer, and responder incarnation are all enforced —
        never optional kwargs a caller can forget.
        """
        envelope = stamp_identity(envelope)
        dest = envelope.dst_peer
        if not dest:
            dest = self.preferred_syncer()
        raw = self.sidecar.rpc(
            dest,
            envelope.encode(),
            timeout=timeout,
            channel="ctl",
        )
        if not raw:
            raise SidecarError("rpc returned empty reply")
        reply = Envelope.decode(raw)
        key = envelope.idempotency_key
        if key and reply.idempotency_key and reply.idempotency_key != key:
            raise SidecarError(
                f"rpc reply nonce mismatch: sent {key!r} got "
                f"{reply.idempotency_key!r}"
            )
        if reply.src_peer and dest and reply.src_peer != dest:
            raise SidecarError(
                f"rpc reply from wrong peer: dialed {dest[-12:]} got "
                f"{reply.src_peer[-12:]}"
            )
        ok, changed = self._mux.gate.admit(reply)
        if changed:
            self._mux.purge_peer(changed)
            self._mux.waiters.invalidate_peer(changed)
        if not ok:
            raise SidecarError(
                "rpc reply rejected by incarnation fence "
                f"(peer {dest[-12:]})"
            )
        return reply

    def send(self, envelope: Envelope) -> None:
        # Unicast is still gossip: trainers cannot be dialed. The
        # destination filters on dst_peer. Bulk already went by push.
        # Control Poll/Deliver/Contribute use rpc() instead.
        self.publish(envelope)

    def publish(self, envelope: Envelope) -> None:
        envelope = stamp_identity(envelope)
        self.sidecar.publish(envelope.plane.topic, envelope.to_gossip())

    def recv(self, plane: Plane | None = None) -> Envelope | None:
        while True:
            with self._mux.lock:
                env = None
                if plane is not None:
                    queue = self._mux.inbox.get(plane)
                    env = queue.popleft() if queue else None
                else:
                    from mesh.runtime.fabric.planes import PLANE_PRIORITY

                    for item in sorted(
                        self._mux.inbox,
                        key=lambda p: PLANE_PRIORITY.get(p, 0),
                        reverse=True,
                    ):
                        queue = self._mux.inbox[item]
                        if queue:
                            env = queue.popleft()
                            break
            if env is None:
                return None
            if self._waiters.offer(env):
                continue
            return env

    def put(self, payload: bytes) -> str:
        return self.sidecar.put(payload)

    def get(
        self,
        cid: str,
        peer: str | None = None,
        *,
        channel: str | None = None,
        owner: int | None = None,
    ) -> bytes:
        try:
            return self.sidecar.get_local(cid)
        except SidecarError:
            # BLOB-SOURCE AFFINITY (2026-08-25, box-B loss postmortem): a
            # degraded uplink shows as PACKET LOSS toward the WAN relays
            # (measured 10% n1->relay_m), and single-stream throughput
            # collapses to ~1-2 Mbps under loss x RTT regardless of link
            # capacity. MESH_FABRIC_BLOB_SOURCES lists peer ids (comma-
            # separated, e.g. a same-DC sibling trainer whose pxp2p CAS
            # caches the same fetched results over a loss-free LAN hop)
            # tried FIRST with a short timeout; any miss/error falls
            # through to the answering peer on the original path. Unset =
            # behavior unchanged.
            preferred = [
                p.strip()
                for p in os.environ.get(
                    "MESH_FABRIC_BLOB_SOURCES", ""
                ).split(",")
                if p.strip() and p.strip() != (peer or "")
            ]
            for source in preferred:
                try:
                    blob = self.sidecar.fetch(
                        cid,
                        peer=source,
                        channel=channel,
                        owner=owner,
                        timeout=float(
                            os.environ.get(
                                "MESH_FABRIC_BLOB_SOURCE_TIMEOUT_S", "20"
                            )
                        ),
                    )
                    self._record_metric("blob_affinity_hits")
                    return blob
                except SidecarError:
                    self._record_metric("blob_affinity_misses")
            # Pull is THE delivery path now (F2: the relay never pushes
            # results). 404 means the CID is genuinely absent at the
            # source -- two looks, no hammering. Everything else
            # (502/504/URLError) is transport and retries with backoff;
            # h_fetch distinguishes the two since F4.
            last: BaseException | None = None
            max_tries = 5
            for attempt in range(max_tries):
                try:
                    return self.sidecar.fetch(
                        cid, peer=peer, channel=channel, owner=owner
                    )
                except SidecarError as exc:
                    last = exc
                    if "-> 404" in str(exc) and attempt >= 1:
                        break
                    if attempt < max_tries - 1:
                        time.sleep(0.3 * (attempt + 1))
            assert last is not None
            raise last

    def _record_metric(self, name: str) -> None:
        try:
            counts = getattr(self, "_affinity_metrics", None)
            if counts is None:
                counts = self._affinity_metrics = {}
            counts[name] = counts.get(name, 0) + 1
            if counts[name] in (1, 100, 1000) or counts[name] % 5000 == 0:
                logger.info(
                    "blob_affinity %s=%d", name, counts[name]
                )
        except Exception:  # noqa: BLE001 - telemetry only
            pass

    def push(
        self,
        peer: str,
        cid: str,
        payload: bytes,
        *,
        channel: str | None = None,
        owner: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self.sidecar.push(
            peer,
            cid,
            payload,
            channel=channel,
            owner=owner,
            timeout=timeout,
        )

    def requeue(self, envelope: Envelope) -> None:
        with self._mux.lock:
            self._mux.inbox[envelope.plane].appendleft(envelope)

    def requeue_back(self, envelope: Envelope) -> None:
        with self._mux.lock:
            self._mux.inbox[envelope.plane].append(envelope)

    def preferred_syncer(self) -> str:
        if self._syncer_peer:
            return self._syncer_peer
        peers = self.sidecar.peers()
        if not peers:
            raise RuntimeError(
                "sidecar has no peers; set MESH_FABRIC_SYNCER_PEER"
            )
        ranked = sorted(
            peers,
            key=lambda p: (
                float("inf")
                if p.get("rtt_ms") is None
                else float(p["rtt_ms"]),
                str(p.get("peer") or ""),
            ),
        )
        peer = str(ranked[0].get("peer") or "")
        if not peer:
            raise RuntimeError("sidecar peer list had no peer ids")
        return peer
