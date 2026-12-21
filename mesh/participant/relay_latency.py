"""A learner's own measurement of its round trip to every relay, and the order of relays it yields.

Used only when a run seals ``relay_tier_policy.wide_area.relay_band_ms`` (mesh/control/wide_area.py);
without it nothing here is built and every relay list is used in the order it had before.

Why: learners were spread over the relays by a hash of their key. On one machine or one LAN that is right.
With trusted hosts in four regions and learners all over the world it sends three learners of four to a
relay on another continent, and every exchange of the join and of every round pays that distance.

What it does. ``measure`` sends a few ``Backbone.Ping`` requests (the relay's unauthenticated O(1) answer)
to every relay over the trunk lane's channels, all relays at once, and keeps the SHORTEST time of each relay
(a request that found its channel still connecting, or that the link stalled, is longer and so not kept).
``order`` sorts relays by that time in steps of the sealed band, counted from the nearest relay that
answers: relays less than one band farther than the nearest are equally near, and among those the learner's key decides (rendezvous hashing), so the learners of one region
spread evenly over that region's relays and do not all pick the one that answered a millisecond sooner.
Relays that did not answer, or that the caller reported failed since, come last. The measurement is the
learner's own and binds nobody: a relay that is full refuses a new session (sealed
``learner_tier.max_learners_per_relay``: RELAY_BUSY) and the learner takes the next relay of its order.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable

PROBES = 2                 # requests per relay per measurement, one after the other
PROBE_TIMEOUT_S = 4.0      # one request (a relay farther than this is treated as not answering)
FAILED_FOR_S = 60.0        # a relay reported failed is ranked last for this long, or until it is measured again


def _ping(channel: Any, timeout_s: float) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import backbone_pb2_grpc as rpc

    rpc.BackboneStub(channel).Ping(pb.PingRequest(), timeout=timeout_s)


class RelayLatency:
    """Shortest measured round trip per relay endpoint (``host:port``), and the order that follows."""

    def __init__(self, *, band_ms: int, key: bytes, clock: Callable[[], float] = time.monotonic,
                 ping: Callable[[Any, float], None] = _ping) -> None:
        if int(band_ms) < 1:
            raise ValueError("band_ms")
        self.band_ms = int(band_ms)
        self._key = bytes(key)
        self._clock = clock
        self._ping = ping
        self._lock = threading.Lock()
        self._rtt_ms: dict[str, float] = {}          # endpoint -> shortest of the last measurement
        self._failed_until: dict[str, float] = {}
        self.measured_at: float | None = None
        self.measurements = 0

    # ---- measuring ------------------------------------------------------------------------------
    def measure(self, channels: Mapping[str, Any], *, parallel: int = 8, probes: int = PROBES,
                timeout_s: float = PROBE_TIMEOUT_S) -> dict[str, float | None]:
        """Ping every channel ``probes`` times, at most ``parallel`` relays at once. Returns and remembers
        the shortest time per endpoint in ms (None: no request answered)."""
        result: dict[str, float | None] = {}
        gate = threading.Semaphore(max(1, int(parallel)))

        def one(endpoint: str, channel: Any) -> None:
            with gate:
                times: list[float] = []
                for _ in range(max(1, int(probes))):
                    t = time.monotonic()
                    try:
                        self._ping(channel, timeout_s)
                    except Exception:  # noqa: BLE001 - not answering is a result
                        continue
                    times.append((time.monotonic() - t) * 1000.0)
                result[endpoint] = min(times) if times else None

        threads = [threading.Thread(target=one, args=(e, c), name="relay-latency", daemon=True)
                   for e, c in channels.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        now = self._clock()
        with self._lock:
            for endpoint, rtt in result.items():
                if rtt is None:
                    self._rtt_ms.pop(endpoint, None)
                    self._failed_until[endpoint] = now + FAILED_FOR_S
                else:
                    self._rtt_ms[endpoint] = rtt
                    self._failed_until.pop(endpoint, None)
            self.measured_at = now
            self.measurements += 1
        return result

    def note_failed(self, endpoint: str) -> None:
        """The caller could not use this relay: rank it last until it is measured again or the time passes."""
        with self._lock:
            self._failed_until[str(endpoint)] = self._clock() + FAILED_FOR_S

    # ---- reading --------------------------------------------------------------------------------
    def rtt_ms(self, endpoint: str) -> float | None:
        with self._lock:
            return self._rtt_ms.get(str(endpoint))

    def _base(self, now: float) -> float | None:
        """The shortest time of a relay that is measured and not reported failed (lock held)."""
        live = [v for e, v in self._rtt_ms.items() if self._failed_until.get(e, 0.0) <= now]
        return min(live) if live else None

    def band(self, endpoint: str) -> int | None:
        """How many whole bands farther than the nearest answering relay (0: as near as any); None when
        not measured."""
        now = self._clock()
        with self._lock:
            rtt, base = self._rtt_ms.get(str(endpoint)), self._base(now)
        return None if rtt is None or base is None else max(0, int((rtt - base) // self.band_ms))

    def _rank(self, endpoint: str, now: float, base: float | None) -> tuple:
        rtt = self._rtt_ms.get(endpoint)
        failed = self._failed_until.get(endpoint, 0.0) > now
        tie = hashlib.sha256(self._key + b"\x00" + endpoint.encode()).digest()
        if failed:
            return (2, 0, tie)
        if rtt is None or base is None:
            return (1, 0, tie)
        return (0, max(0, int((rtt - base) // self.band_ms)), tie)

    def order(self, endpoints: Sequence[str]) -> list[str]:
        """``endpoints`` nearest band first; inside a band by this learner's key; unmeasured, then failed, last."""
        now = self._clock()
        with self._lock:
            base = self._base(now)
            return sorted(dict.fromkeys(str(e) for e in endpoints), key=lambda e: self._rank(e, now, base))

    def nearer_than(self, current: str, endpoints: Sequence[str]) -> str | None:
        """The first relay of the order when it is at least one whole band nearer than ``current`` (a learner
        whose relay came back, or that was turned away while its region was full); else None."""
        ordered = self.order(endpoints)
        if not ordered:
            return None
        best, mine = self.band(ordered[0]), self.band(current)
        now = self._clock()
        with self._lock:
            current_failed = self._failed_until.get(str(current), 0.0) > now
        if best is None or ordered[0] == current:
            return None
        if mine is None or current_failed or mine > best:
            return ordered[0]
        return None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"band_ms": self.band_ms, "measurements": self.measurements,
                    "rtt_ms": {e: round(v, 1) for e, v in sorted(self._rtt_ms.items())}}


def for_run(run_object, *, key: bytes) -> RelayLatency | None:
    """The measurement object for a run, or None when the run does not seal ``relay_band_ms``."""
    from mesh.control import wide_area

    band = wide_area.value(run_object, "relay_band_ms")
    return None if band is None else RelayLatency(band_ms=int(band), key=key)


def measure_endpoints(latency: RelayLatency, endpoints: Sequence[str], *, parallel: int = 8,
                      keep: Callable[[list[str]], Sequence[str]] | None = None) -> dict[str, Any]:
    """Open the trunk lane's channel to every endpoint (together), measure, and close the channels again,
    except those of the endpoints ``keep(order)`` names: these are returned for the caller to use."""
    from mesh.runtime.backbone.trunk_transport import open_channels

    channels = open_channels(list(endpoints), parallel=max(1, int(parallel)))
    try:
        latency.measure(channels, parallel=max(1, int(parallel)))
        wanted = set(keep(latency.order(list(endpoints))) if keep is not None else ())
    except BaseException:
        wanted = set()
        raise
    finally:
        for endpoint in [e for e in channels if e not in wanted]:
            try:
                channels.pop(endpoint).close()
            except Exception:  # noqa: BLE001
                pass
    return channels


def order_peers(latency: RelayLatency, pool: Any, peers: Sequence[bytes]) -> list[bytes]:
    """Relay peer ids in the order of their endpoints (a peer whose endpoint cannot be resolved comes last)."""
    by_endpoint: dict[str, bytes] = {}
    unresolved: list[bytes] = []
    for peer in peers:
        try:
            by_endpoint.setdefault(str(pool.endpoint(bytes(peer))), bytes(peer))
        except Exception:  # noqa: BLE001
            unresolved.append(bytes(peer))
    return [by_endpoint[e] for e in latency.order(list(by_endpoint))] + unresolved
