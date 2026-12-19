"""Relay->relay EVL forwarding: one outbox per peer relay.

b134 relay_a (homes 9/16 owners, forwards most EVL rows): every leg went
into ONE shared deque served by one pool of 8 workers. A jammed peer
(relay_d, ~1.6 s per leg) took ~60% of the worker time, so the queue sat
at its 8192 cap with ~850 s of wait per leg; the drain snapshot
re-appended undispatched legs behind newer ones and ran from two threads,
so ~50% of same-peer consecutive sends put an OLDER version of a key
after a newer one (the peer parks the newer patch behind a gap); and an
overflow popleft-dropped legs for anti-entropy to refill.

Here each peer has its own FIFO and its own sender threads:

* a slow peer only delays itself;
* per (peer, key) at most ONE leg is in flight and legs of a key leave in
  queue order -- a sender skips a leg whose key is busy (or held by an
  earlier leg) and takes the next free one; a failed leg goes back to the
  FRONT, so a retry never lands behind a newer version of its key;
* a queued keyframe supersedes the queued (not in-flight) lower-version
  legs of the same single key (a keyframe re-roots the peer's bank, so the
  older rows are no longer needed to install it);
* a completed leg wakes the next sender at once (condition variable, no
  polling, no whole-queue rescans on publish);
* nothing is silently dropped: on overflow (legs or bytes) the leg's keys
  go to a per-peer needs-resync set; later legs of those keys are absorbed
  into it, and once the queue drains below half its bounds a sender builds
  ONE targeted catch-up leg per batch of keys -- the relay's current
  absolute for each key (``log.plan`` with no base) -- queued behind every
  earlier leg of those keys. A key leaves the set only once its absolute is
  on a catch-up leg or the relay's log establishes it has no such key; a
  key the build could not cover (truncated plan, applier behind, encode
  unavailable) goes back into the set and is retried (after a backoff
  while a build makes no progress);
* a failed leg (transport error or a transient refusal such as the peer's
  ``ingest_busy`` backpressure) backs the whole peer off exponentially and
  is retried in order.

Torch-free; the server supplies ``send`` (one RelayDeliver) and ``resync``
(one catch-up payload) callbacks.
"""

from __future__ import annotations

import threading
import os
import time
from collections import deque
from dataclasses import dataclass, field

from mesh.runtime import threads as _mesh_threads


@dataclass(eq=False)
class EvlLeg:
    """One publication bound for one peer. ``keys`` = {(run_id, wire_key)}
    the payload carries (empty = unknown: never ordered, never resynced)."""

    run_id: str
    hdr: object
    payload: bytes
    keys: frozenset = frozenset()
    version: int = -1
    keyframe: bool = False
    enqueued: float = field(default_factory=time.monotonic)
    attempts: int = 0
    ready: bool = True  # False: a resync placeholder still being built


class EvlPeerOutbox:
    """The forwarding outbox of ONE peer relay (see the module doc)."""

    def __init__(
        self, endpoint: str, *, send, resync, record, workers: int = 8,
        max_legs: int = 8192, max_bytes: int = 1 << 30,
        max_attempts: int = 20, backoff_base_s: float = 1.0,
        backoff_max_s: float = 60.0, resync_batch: int = 8,
    ):
        self.endpoint = str(endpoint)
        self._send = send  # (leg) -> True settled / False retry
        # (run_id, hdr, [wire_key]) -> (built, pending): built = (hdr, payload)
        # or None; pending = the wire keys NOT covered that must be retried
        # (keys neither built nor pending are established absent).
        self._resync = resync
        self._record = record
        self._max_legs = max(1, int(max_legs))
        self._max_bytes = max(1, int(max_bytes))
        self._max_attempts = max(1, int(max_attempts))
        self._backoff_base_s = max(0.0, float(backoff_base_s))
        self._backoff_max_s = max(0.0, float(backoff_max_s))
        self._resync_batch = max(1, int(resync_batch))
        self._cv = threading.Condition()
        self._queue: deque = deque()
        self._bytes = 0
        self._inflight = 0
        self._inflight_keys: set = set()
        self._needs_resync: dict = {}  # (run_id, wire_key) -> newest diverted header
        self._resyncing = False
        self._resync_after = 0.0
        self._resync_retries = 0
        self._backoff_until = 0.0
        self._backoff_set_at = 0.0
        self._failures = 0
        self._stopped = False
        self._threads = []
        for n in range(max(1, int(workers))):
            thread = _mesh_threads.Thread(
                target=self._worker, name=f"backbone-evl-forward-{n}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    # ------------------------------------------------------------ intake --
    def push(self, leg: EvlLeg) -> bool:
        """Queue one leg. False = not queued (stopped, or its keys went to
        the needs-resync set -- counted, never silent)."""
        if os.environ.get('MESH_DYN_ENABLE') == '1':
            # A1 I-01: the legacy outbox has no committed HeadRecord proof.
            # Dynamic replicas prepare bytes through E's durability seam.
            return False
        with self._cv:
            if self._stopped:
                return False
            if leg.keys and any(k in self._needs_resync for k in leg.keys):
                # A catch-up for this key is pending: it will carry the
                # relay's CURRENT absolute, which covers this leg too.
                self._divert(leg)
                self._record("evl_outbox_resync_absorbed")
                return False
            if leg.keyframe and len(leg.keys) == 1:
                self._coalesce(leg)
            size = len(leg.payload)
            if self._queue and (
                len(self._queue) >= self._max_legs
                or self._bytes + size > self._max_bytes
            ):
                self._record("evl_outbox_overflow")
                if leg.keys:
                    self._divert(leg)
                else:
                    self._record("evl_outbox_dropped")
                self._cv.notify()
                return False
            self._queue.append(leg)
            self._bytes += size
            self._cv.notify()
        self._record("evl_outbox_queued")
        return True

    def _divert(self, leg: EvlLeg) -> None:
        """(under _cv) the leg's keys join the needs-resync set."""
        for key in leg.keys:
            if key not in self._needs_resync:
                self._record("evl_outbox_resync_keys")
            self._needs_resync[key] = leg.hdr

    def _coalesce(self, leg: EvlLeg) -> None:
        """(under _cv) drop queued, ready, lower-version legs of the same
        single key: the new keyframe re-roots the peer without them."""
        superseded = [
            old for old in self._queue
            if old.ready and old.keys == leg.keys and old.version < leg.version
        ]
        for old in superseded:
            self._queue.remove(old)
            self._bytes -= len(old.payload)
            self._record("evl_outbox_coalesced")

    # ------------------------------------------------------------ senders --
    def _take(self):
        """(under _cv) -> (action, item): ("send", leg), ("resync",
        placeholder), or (None, seconds to wait)."""
        now = time.monotonic()
        if now < self._backoff_until:
            return None, self._backoff_until - now
        blocked = set(self._inflight_keys)
        for idx, leg in enumerate(self._queue):
            if leg.ready and not (leg.keys & blocked):
                del self._queue[idx]
                self._inflight += 1
                self._inflight_keys |= leg.keys
                if leg.attempts:
                    self._record("evl_outbox_retries")
                return "send", leg
            blocked |= leg.keys
        if self._needs_resync and not self._resyncing and now < self._resync_after:
            return None, min(1.0, self._resync_after - now)
        if (
            self._needs_resync and not self._resyncing
            and 2 * self._bytes <= self._max_bytes
            and 2 * len(self._queue) <= self._max_legs
        ):
            first_key, hdr = next(iter(self._needs_resync.items()))
            run_id = first_key[0]
            composer = int(getattr(hdr, "composer_id", 0))
            batch = [
                key for key, h in self._needs_resync.items()
                if key[0] == run_id and int(getattr(h, "composer_id", 0)) == composer
            ][: self._resync_batch]
            for key in batch:
                del self._needs_resync[key]
            # Placeholder at the TAIL: behind every earlier leg of these
            # keys, ahead of every later one (which now queue normally).
            placeholder = EvlLeg(
                run_id=run_id, hdr=hdr, payload=b"", keys=frozenset(batch),
                ready=False,
            )
            self._queue.append(placeholder)
            self._resyncing = True
            return "resync", placeholder
        return None, 1.0

    def _worker(self) -> None:
        while True:
            with self._cv:
                while True:
                    if self._stopped:
                        return
                    action, item = self._take()
                    if action is not None:
                        break
                    self._cv.wait(timeout=max(0.001, min(1.0, item)))
            if action == "resync":
                self._build_resync(item)
                continue
            started = time.monotonic()
            try:
                settled = bool(self._send(item))
            except Exception:  # noqa: BLE001 - never lose a leg
                self._record("evl_outbox_errors")
                settled = False
            self._settle(item, settled, started)

    def _settle(self, leg: EvlLeg, settled: bool, started: float) -> None:
        with self._cv:
            self._inflight -= 1
            self._inflight_keys -= leg.keys
            if settled:
                self._failures = 0
                self._bytes -= len(leg.payload)
            else:
                leg.attempts += 1
                self._backoff(started)
                if leg.attempts >= self._max_attempts and leg.keys:
                    self._bytes -= len(leg.payload)
                    self._divert(leg)
                    self._record("evl_outbox_resync_gave_up")
                else:
                    # FRONT: it was the oldest queued leg of each of its keys.
                    self._queue.appendleft(leg)
            self._cv.notify_all()

    def _backoff(self, started: float) -> None:
        """(under _cv) back the peer off; sends that started before the
        current backoff was set do not escalate it again."""
        if started < self._backoff_set_at:
            return
        self._failures += 1
        now = time.monotonic()
        delay = min(
            self._backoff_max_s,
            self._backoff_base_s * (2.0 ** min(self._failures, 6)),
        )
        self._backoff_set_at = now
        self._backoff_until = max(self._backoff_until, now + delay)

    def _build_resync(self, placeholder: EvlLeg) -> None:
        keys = sorted(placeholder.keys)
        hdr = placeholder.hdr
        try:
            built, pending = self._resync(
                placeholder.run_id, hdr, [key[1] for key in keys]
            )
            pending = {str(k) for k in (pending or ())}
        except Exception:  # noqa: BLE001 - keys go back to the set
            self._record("evl_outbox_resync_errors")
            built, pending = None, {key[1] for key in keys}
        with self._cv:
            self._resyncing = False
            if built:
                placeholder.hdr, placeholder.payload = built
                placeholder.ready = True
                self._bytes += len(placeholder.payload)
                self._record("evl_outbox_resync_legs")
            else:
                self._queue.remove(placeholder)
            retry = [key for key in keys if key[1] in pending]
            if retry:
                # Not covered (truncated plan, applier behind, encode slot
                # unavailable): pending again, retried.
                for key in retry:
                    self._needs_resync.setdefault(key, hdr)
                self._record("evl_outbox_resync_pending", float(len(retry)))
            if retry and not built:
                # No progress at all: back off before the next build.
                self._resync_retries += 1
                self._resync_after = time.monotonic() + min(
                    30.0, 0.5 * (2.0 ** min(self._resync_retries - 1, 6))
                )
            else:
                self._resync_retries = 0
            if not built and not retry:
                # This relay's log holds none of those keys: nothing to
                # catch the peer up to (its anti-entropy still runs).
                self._record("evl_outbox_resync_empty")
            self._cv.notify_all()

    # --------------------------------------------------------- lifecycle --
    def stop(self, timeout: float = 1.0) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def depth(self) -> int:
        """Legs queued or in flight (catch-up placeholders included)."""
        with self._cv:
            return len(self._queue) + self._inflight

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._cv:
            oldest = min((leg.enqueued for leg in self._queue), default=now)
            return {
                "depth": float(len(self._queue)),
                "bytes": float(self._bytes),
                "inflight": float(self._inflight),
                "oldest_age_s": float(now - oldest),
                "needs_resync": float(len(self._needs_resync)),
                "backoff_s": float(max(0.0, self._backoff_until - now)),
            }
