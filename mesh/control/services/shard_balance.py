"""Sealed ``relay_tier_policy.grant_shard_balance``: grant shard leadership follows the live relays.

Without the key nothing here runs and the grant shard elections are the base's.

What was wrong (unpublished engineering notes section 1.5, unpublished engineering notes section 1): a profile seals one grant
shard per relay. When a relay dies, its shard is free once its election lease runs out (15 s), and the
first relay whose poll sees the free row takes it: the election does not look at how many shards a
candidate already leads. (Its deferral for a relay that already leads a shard is measured from the first
time that relay ever saw a free shard, which is the cluster start, so after the first minutes it defers
nothing.) The heir then leads two shards for good: nothing gives one back when the dead relay returns.

The rules, all decided by each relay alone from the shard leader rows in the control store (the authority
for who leads) and a bounded reachability probe of the relays it would defer or hand over to:

* **A vacant shard goes to the live relay that leads the fewest.** A relay that sees a shard that had a
  leader become vacant waits ``STEP_S`` per shard it leads, plus up to ``JITTER_S`` by its hash rank for
  that shard, before it runs the unchanged election; and ``LIGHTER_S`` more when a relay that leads
  FEWER shards than it answers a probe. A relay that is a voter of the control store's services (it is a
  candidate for the heads, quorum, members and projection services: three relays of twelve) counts as
  leading one shard more in this wait, so that the shard of a dead relay goes to a relay without that
  work when one is alive (rung ``e1``: the heir was a voter and its commit queue timed out 118 requests in
  the 40 s it led two shards). Every check of the election itself (candidate guard, floor,
  lease, compare) is unchanged: the rule only orders who asks first.
* **A relay over its share hands a shard over.** A relay that leads at least two shards more than some
  reachable relay (which is the case whenever it leads more than ceil(shards / live relays)) for
  ``settle_s`` without a break hands one over: the highest numbered shard that is not its preferred one.
  The hand-over is the existing release of an election by its leader (T-56.R): the relay first stops
  admitting requests for that shard (they are answered RETRY_NOT_LEADER, which callers retry), lets the
  requests it admitted before finish under their unchanged leader guard for at most ``DRAIN_S``, then
  deletes its leader row and closes the generation in one transaction. The lighter relay takes the
  vacant shard by the rule above. The shard is without a leader for the drain plus one election: about
  two seconds, against a lease of ``lease_ttl_s``.
* **Hysteresis.** Being over the share must last ``settle_s`` before a hand-over; after one the relay
  hands nothing over for ``settle_s`` times a factor that doubles with every hand-over (at most
  ``BACKOFF_MAX``) and returns to one after ``CALM_FACTOR * settle_s`` without being over its share. So
  whatever makes a hand-over fail (a taker that answers probes and never takes the shard), one relay
  moves leadership at most a bounded number of times.
* ``lease_ttl_s``: the lease of the grant shard elections and their retention elections (the base: 15).
  A dead leader's shard is vacant after at most that long.
"""
from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections.abc import Mapping
from time import monotonic

from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)

KEY = "grant_shard_balance"
SETTLE_MIN_S, SETTLE_MAX_S = 2, 300
LEASE_MIN_S, LEASE_MAX_S = 3, 15
STEP_S = 0.5            # wait per shard already led before asking for a vacant one
JITTER_S = 0.4          # spread of relays that lead equally many, by hash rank (under one STEP_S)
LIGHTER_S = 3.0         # extra wait when a relay that leads fewer is reachable
DRAIN_S = 1.5           # longest wait for admitted requests before the release
PROBE_S = 0.4           # one reachability probe
PROBES = 4              # most probes per decision
CHECK_S = 1.0           # a relay over one shard looks at the leader rows this often
BACKOFF_MAX = 64
CALM_FACTOR = 10


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, "settle_s": 2..300, "lease_ttl_s": 3..15}``, nothing else."""
    if (not isinstance(value, Mapping) or set(value) != {"v", "settle_s", "lease_ttl_s"}
            or type(value["v"]) is not int or value["v"] != 1
            or type(value["settle_s"]) is not int or not SETTLE_MIN_S <= value["settle_s"] <= SETTLE_MAX_S
            or type(value["lease_ttl_s"]) is not int or not LEASE_MIN_S <= value["lease_ttl_s"] <= LEASE_MAX_S):
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.{KEY} must be {{v: 1, settle_s: {SETTLE_MIN_S}..{SETTLE_MAX_S}, "
                       f"lease_ttl_s: {LEASE_MIN_S}..{LEASE_MAX_S}}}")
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object, or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


def share(shards: int, live_relays: int) -> int:
    """The most shards one relay leads when leadership is balanced: ceil(shards / live relays)."""
    return int(shards) if live_relays < 1 else math.ceil(int(shards) / int(live_relays))


def _rank(shard: int, peer: bytes, peers) -> float:
    """Position of ``peer`` among ``peers`` in the hash order of this shard, 0.0 (first) to 1.0."""
    def key(p):
        return hashlib.sha256(b"grant-shard-balance\x00" + str(int(shard)).encode() + b"\x00" + bytes(p)).digest()
    ordered = sorted({bytes(p) for p in peers} | {bytes(peer)}, key=key)
    return 0.0 if len(ordered) < 2 else ordered.index(bytes(peer)) / (len(ordered) - 1)


class ShardBalance:
    """One per relay process, shared by the data services of all its grant shards.

    ``relays_fn()``: peer ids of the active relays. ``leaders_fn()``: ``{shard: peer id}`` from the
    control store. ``reachable_fn(peer)``: a bounded probe. ``led_fn()``: the shards this process leads
    now. ``in_flight_fn()``: an opaque set of the grant requests this relay has admitted and not answered.
    """

    def __init__(self, block, *, shard_count: int, local_peer: bytes, preferred_shard: int, relays_fn, leaders_fn,
                 reachable_fn, led_fn, in_flight_fn=None, other_work_fn=None, heads_leader_fn=None,
                 clock=monotonic):
        block = validate(block)
        self.settle_s = float(block["settle_s"])
        self.lease_ttl_s = int(block["lease_ttl_s"])
        self.shard_count = int(shard_count)
        self.local_peer = bytes(local_peer)
        self.preferred_shard = int(preferred_shard)
        self._relays_fn, self._leaders_fn, self._reachable_fn = relays_fn, leaders_fn, reachable_fn
        self._led_fn, self._in_flight_fn, self._clock = led_fn, in_flight_fn, clock
        self._other_work_fn = other_work_fn      # shards' worth of other elected work of this relay (0 or 1)
        # The relay that leads the heads service counts as leading one shard more when others look for a
        # relay that leads fewer: the data service keeps the heads leader from asking for a shard for 3 s
        # (its own older rule, so that head publication and a grant shard do not share a process), so a
        # shard handed to it is taken by another relay first, which then leads two and hands it on: in rung
        # c21829e1e_p01_s101 shard 8 was handed over nine times in 400 s that way.
        self._heads_leader_fn = heads_leader_fn
        self._lock = threading.Lock()
        self._over_since = None
        self._calm_since = None
        self._no_shed_before = 0.0
        self._backoff = 1
        self._next_check = 0.0
        self._taker = None
        self._drain = {}             # shard -> requests admitted before its hand-over began
        self.handed_over = 0

    # -- shared reads -----------------------------------------------------------------
    def _counts(self):
        relays = [bytes(p) for p in self._relays_fn()]
        counts = {p: 0 for p in relays}
        for _shard, peer in self._leaders_fn().items():
            counts[bytes(peer)] = counts.get(bytes(peer), 0) + 1
        return relays, counts

    def _lighter_reachable(self, shard: int, below: int):
        """A reachable relay that leads at most ``below`` shards (fewest first), or None."""
        relays, counts = self._counts()
        try:
            heads_leader = self._heads_leader_fn() if self._heads_leader_fn is not None else None
        except Exception:
            heads_leader = None
        if heads_leader is not None and bytes(heads_leader) in counts:
            counts[bytes(heads_leader)] += 1
        cands = sorted((p for p in counts if p != self.local_peer and counts[p] <= below),
                       key=lambda p: (counts[p], _rank(shard, p, relays)))
        for peer in cands[:PROBES]:
            try:
                if self._reachable_fn(peer):
                    return peer
            except Exception:           # a probe that fails is a relay that is not reachable
                continue
        return None

    def led_count(self) -> int:
        return len(self._led_fn())

    # -- the election order -----------------------------------------------------------
    def acquire_delay(self, shard: int) -> float:
        """Seconds this relay waits before it asks for a shard that had a leader and is vacant now."""
        led = len(self._led_fn())
        relays = [bytes(p) for p in self._relays_fn()]
        if led == 0 and int(shard) == self.preferred_shard:
            return 0.0
        try:
            other = max(0, int(self._other_work_fn())) if self._other_work_fn is not None else 0
        except Exception:
            other = 0
        delay = STEP_S * (led + other) + JITTER_S * _rank(shard, self.local_peer, relays)
        if led > 0:
            try:
                lighter = self._lighter_reachable(shard, led - 1)
            except Exception as exc:    # the leader rows could not be read: ask in the plain order
                log.info("GRANT_SHARD_BALANCE vacancy shard=%d leader rows unreadable: %s", shard, exc)
                lighter = None
            if lighter is not None:
                delay += LIGHTER_S
        log.info("GRANT_SHARD_BALANCE vacancy shard=%d led=%d other_work=%d wait_s=%.2f", shard, led, other, delay)
        return delay

    # -- the hand-over ----------------------------------------------------------------
    def should_shed(self, shard: int) -> bool:
        """True when this relay should hand ``shard`` over now (it then calls ``begin_drain``)."""
        now = self._clock()
        with self._lock:
            led = sorted(self._led_fn())
            if len(led) < 2:
                self._over_since = None
                if self._calm_since is None:
                    self._calm_since = now
                elif now - self._calm_since >= CALM_FACTOR * self.settle_s:
                    self._backoff = 1
                return False
            victim = max((s for s in led if s != self.preferred_shard), default=None)
            if victim is None or int(shard) != victim or now < self._no_shed_before or now < self._next_check:
                return False
            self._next_check = now + CHECK_S
            try:
                taker = self._lighter_reachable(shard, len(led) - 2)
            except Exception as exc:
                log.info("GRANT_SHARD_BALANCE over share, leader rows unreadable: %s", exc)
                return False
            if taker is None:
                self._over_since = None      # nobody to hand over to: leading more than one is right
                return False
            self._calm_since = None
            if self._over_since is None:
                self._over_since = now
                log.info("GRANT_SHARD_BALANCE over share: leads %s, relay %s leads at least two fewer; "
                         "hand-over of shard %d in %.0f s if it stays so", led, taker.hex()[:16], shard, self.settle_s)
                return False
            if now - self._over_since < self.settle_s:
                return False
            self._taker = taker
            return True

    def begin_drain(self, shard: int) -> None:
        fn = self._in_flight_fn
        with self._lock:
            try:
                self._drain[int(shard)] = (self._clock(), set(fn()) if fn is not None else set())
            except Exception:
                self._drain[int(shard)] = (self._clock(), set())

    def drained(self, shard: int) -> bool:
        """True once every request admitted before the hand-over began is answered, or after DRAIN_S."""
        with self._lock:
            began, before = self._drain.get(int(shard), (self._clock() - DRAIN_S, set()))
        if self._clock() - began >= DRAIN_S or not before:
            return True
        try:
            return not (before & set(self._in_flight_fn()))
        except Exception:
            return True

    def shed_released(self, shard: int, ok: bool) -> None:
        now = self._clock()
        with self._lock:
            self._drain.pop(int(shard), None)
            self._over_since = None
            self._no_shed_before = now + self.settle_s * self._backoff
            self._backoff = min(BACKOFF_MAX, self._backoff * 2)
            self.handed_over += 1
            taker = self._taker
        log.warning("GRANT_SHARD_HANDED_OVER shard=%d released=%s to_relay=%s next_hand_over_not_before_s=%.0f",
                    shard, ok, taker.hex()[:16] if taker else "none", self._no_shed_before - now)
