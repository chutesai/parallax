"""What one learner may take from a relay's trunk reads per hour (sealed
``legacy_trunk_home.relay_egress_budget``).

A learner that keeps downloading and installs nothing was seen on real
hardware (168 GB in 17 minutes on one learner's interface). A relay with this
key sealed counts the model bytes it serves on the trunk read calls (published
blobs and absolutes) per caller over a moving hour, raises an alarm the first
time a caller passes its budget in an hour, and, only when the sealed value
says ``refuse``, answers further reads of that caller with a refusal until its
hour has drained.

Who a caller is: trunk reads are public and carry no signature. A relay knows
the address a call comes from, and a learner under this key names its node id
in a request header. Neither is proof: a learner can name another id, and
learners behind one router share an address. So a call is counted against BOTH
``node:<id>@<address>`` (budget: ``mib_per_learner_hour``) and
``addr:<address>`` (budget: ``mib_per_address_hour``, default four times the
learner budget). A learner that changes the id it names stays under its
address; many learners behind one address need the address budget sealed for
them. The alarm is for operators; nothing in training depends on it.

What a caller cannot do to the table (review finding H5): the ids a caller
names live in their own bounded table and can never push an address out of
the address table; an entry that is over its budget is not the one evicted
when a table is full; all addresses of one IPv6 /64 are one address (the owner
of a network has as many addresses in it as it likes); and a read is checked
and counted in ONE step (``admit``) before it is served, so reads in flight
together cannot all pass a check made before any of them was counted.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable

__all__ = ["READER_HEADER", "EgressMeter", "caller_keys", "meter_from_sealed", "validate_sealed"]

READER_HEADER = "x-mesh-trunk-reader"
_WINDOW_S = 3600.0
_BUCKET_S = 60.0
_MAX_CALLERS = 65536
_KEYS = {"v", "mib_per_learner_hour", "mib_per_address_hour", "refuse"}


def validate_sealed(value: Any) -> None:
    """Refuse a malformed sealed ``relay_egress_budget`` (ValueError)."""
    if not isinstance(value, dict):
        raise ValueError("relay_egress_budget must be a map")
    unknown = sorted(set(value) - _KEYS)
    if unknown:
        raise ValueError(f"relay_egress_budget has unknown keys {unknown}")
    if value.get("v") != 1:
        raise ValueError("relay_egress_budget.v must be 1")
    for key in ("mib_per_learner_hour", "mib_per_address_hour"):
        if key in value or key == "mib_per_learner_hour":
            raw = value.get(key)
            if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= 100_000_000:
                raise ValueError(f"relay_egress_budget.{key} must be an integer number of MiB in 1..100000000")
    if "refuse" in value and type(value["refuse"]) is not bool:
        raise ValueError("relay_egress_budget.refuse must be a boolean")
    if "mib_per_address_hour" in value and value["mib_per_address_hour"] < value["mib_per_learner_hour"]:
        raise ValueError("relay_egress_budget.mib_per_address_hour must not be below mib_per_learner_hour")


def _address_of(peer: str) -> str:
    """The address a budget is kept for: an IPv4 address, or the /64 network of an IPv6 address."""
    peer = str(peer or "")
    if not peer.startswith(("ipv4:", "ipv6:")):
        return peer[:128] or "unknown"
    kind, _, rest = peer.partition(":")
    host = rest.rsplit(":", 1)[0] if ":" in rest else rest
    if kind == "ipv4":
        return f"ipv4:{host}"[:128]
    import ipaddress

    text = host.strip("[]").split("%", 1)[0]
    try:
        ip = ipaddress.IPv6Address(text)
    except ValueError:
        return f"ipv6:{host}"[:128]
    if ip.ipv4_mapped is not None:
        return f"ipv4:{ip.ipv4_mapped}"
    net = int(ip) >> 64
    return "ipv6:" + ":".join(f"{(net >> shift) & 0xFFFF:x}" for shift in (48, 32, 16, 0))


def caller_keys(peer: str, declared: str) -> tuple[str, ...]:
    """The two things a read is counted against: the address gRPC reports for the caller (its port
    dropped; an IPv6 address by its /64 network) and, when the caller named a node id, that id at
    that address."""
    addr = _address_of(peer)
    declared = str(declared or "").strip()
    if declared.isdigit() and len(declared) <= 12:
        return (f"node:{int(declared)}@{addr}", f"addr:{addr}")
    return (f"addr:{addr}",)


class EgressMeter:
    """Bytes served per caller over a moving hour, against the sealed budgets."""

    def __init__(self, *, bytes_per_learner_hour: int, bytes_per_address_hour: int, refuse: bool = False,
                 clock: Callable[[], float] = time.monotonic, on_alarm: Callable[[dict], None] | None = None) -> None:
        self.bytes_per_learner_hour = int(bytes_per_learner_hour)
        self.bytes_per_address_hour = int(bytes_per_address_hour)
        self.refuse = bool(refuse)
        self._clock = clock
        self._on_alarm = on_alarm
        self._lock = threading.Lock()
        # caller -> deque of [bucket start, bytes]; addresses and caller-named ids in SEPARATE bounded
        # tables, so the ids a caller makes up can never evict an address
        self._tables: dict[str, "OrderedDict[str, deque]"] = {"addr": OrderedDict(), "node": OrderedDict()}
        self._total: dict[str, int] = {}
        self._alarmed: dict[str, float] = {}                         # caller -> when its alarm was raised
        self.counters = {"bytes": 0, "reads": 0, "alarms": 0, "refused": 0}

    def _budget(self, key: str) -> int:
        return self.bytes_per_learner_hour if key.startswith("node:") else self.bytes_per_address_hour

    def _table(self, key: str) -> "OrderedDict[str, deque]":
        return self._tables["node" if key.startswith("node:") else "addr"]

    def _drain(self, key: str, now: float) -> int:
        table = self._table(key)
        buckets = table.get(key)
        if buckets is None:
            return 0
        total = self._total.get(key, 0)
        while buckets and buckets[0][0] <= now - _WINDOW_S:
            total -= buckets.popleft()[1]
        if not buckets:
            table.pop(key, None)
            self._total.pop(key, None)
            return 0
        self._total[key] = total
        return total

    def _evict_one(self, table: "OrderedDict[str, deque]", keep: str) -> None:
        """Make room in a full table: the oldest entry that is NOT over its budget goes (an entry
        over its budget is what the table exists to remember). Only when every entry is over its
        budget does the oldest go."""
        victim = None
        for scanned, old in enumerate(table):
            if old != keep and self._total.get(old, 0) <= self._budget(old):
                victim = old
                break
            if scanned >= 4096:
                break
        if victim is None:
            victim = next((old for old in table if old != keep), None)
        if victim is not None:
            table.pop(victim, None)
            self._total.pop(victim, None)
            self._alarmed.pop(victim, None)

    def _count(self, key: str, nbytes: int, now: float, alarms: list) -> None:
        start = now - (now % _BUCKET_S)
        total = self._drain(key, now)
        table = self._table(key)
        buckets = table.get(key)
        if buckets is None:
            buckets = table[key] = deque()
            while len(table) > _MAX_CALLERS:
                self._evict_one(table, key)
        else:
            table.move_to_end(key)
        if buckets and buckets[-1][0] == start:
            buckets[-1][1] += nbytes
        else:
            buckets.append([start, nbytes])
        total += nbytes
        self._total[key] = total
        budget = self._budget(key)
        if total > budget and self._alarmed.get(key, -_WINDOW_S * 2) <= now - _WINDOW_S:
            self._alarmed[key] = now
            self.counters["alarms"] += 1
            alarms.append({"caller": key, "bytes_last_hour": int(total), "budget_bytes": int(budget),
                           "refusing": bool(self.refuse)})

    def admit(self, keys: tuple[str, ...], nbytes: int) -> str | None:
        """Check the caller against its budgets and count ``nbytes`` in ONE step, before the read is
        served. Under ``refuse`` a caller already over a budget is refused (the reason is returned and
        nothing is counted); otherwise the bytes are counted and None is returned. Reads in flight
        together are therefore each checked against everything admitted before them."""
        nbytes = max(0, int(nbytes))
        now = self._clock()
        alarms: list[dict] = []
        with self._lock:
            if self.refuse:
                for key in keys:
                    if self._drain(key, now) > self._budget(key):
                        self.counters["refused"] += 1
                        return f"egress_budget:{key}"
            if nbytes:
                self.counters["bytes"] += nbytes
                self.counters["reads"] += 1
                for key in keys:
                    self._count(key, nbytes, now, alarms)
        if self._on_alarm is not None:
            for alarm in alarms:
                self._on_alarm(alarm)
        return None

    def adjust(self, keys: tuple[str, ...], delta: int) -> None:
        """Correct what ``admit`` counted once the bytes really served are known (``delta`` below
        zero: fewer were served, or none)."""
        delta = int(delta)
        if delta >= 0:
            if delta:
                self.add(keys, delta)
            return
        with self._lock:
            self.counters["bytes"] = max(0, self.counters["bytes"] + delta)
            for key in keys:
                buckets = self._table(key).get(key)
                if not buckets:
                    continue
                take = min(-delta, int(buckets[-1][1]))
                buckets[-1][1] -= take
                self._total[key] = max(0, self._total.get(key, 0) - take)

    def over_budget(self, keys: tuple[str, ...]) -> str | None:
        """The caller key that is over its budget now, if any (asked before a read is served)."""
        now = self._clock()
        with self._lock:
            for key in keys:
                if self._drain(key, now) > self._budget(key):
                    return key
        return None

    def refuse_now(self, keys: tuple[str, ...]) -> str | None:
        """Under ``refuse``: the reason to refuse this read; None to serve it."""
        if not self.refuse:
            return None
        key = self.over_budget(keys)
        if key is None:
            return None
        with self._lock:
            self.counters["refused"] += 1
        return f"egress_budget:{key}"

    def add(self, keys: tuple[str, ...], nbytes: int) -> list[dict]:
        """Count ``nbytes`` served to the caller. Returns the alarms this raised (one per caller key per
        hour: the first time its moving hour passes its budget)."""
        nbytes = int(nbytes)
        if nbytes <= 0:
            return []
        now = self._clock()
        alarms: list[dict] = []
        with self._lock:
            self.counters["bytes"] += nbytes
            self.counters["reads"] += 1
            for key in keys:
                self._count(key, nbytes, now, alarms)
        if self._on_alarm is not None:
            for alarm in alarms:
                self._on_alarm(alarm)
        return alarms

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            every = [k for table in self._tables.values() for k in list(table)]
            over = [k for k in every if self._drain(k, now) > self._budget(k)]
            top = sorted(((int(v), k) for k, v in self._total.items()), reverse=True)[:8]
            return {"callers": sum(len(t) for t in self._tables.values()), "over_budget_now": len(over),
                    "top": [[k, v] for v, k in top],
                    **{k: int(v) for k, v in self.counters.items()}}


def meter_from_sealed(value: Any, *, on_alarm: Callable[[dict], None] | None = None,
                      clock: Callable[[], float] = time.monotonic) -> EgressMeter | None:
    """The meter a sealed ``relay_egress_budget`` selects; None when the key is absent."""
    if value is None:
        return None
    validate_sealed(value)
    learner = int(value["mib_per_learner_hour"]) << 20
    address = int(value.get("mib_per_address_hour", 4 * int(value["mib_per_learner_hour"]))) << 20
    return EgressMeter(bytes_per_learner_hour=learner, bytes_per_address_hour=address, refuse=bool(value.get("refuse", False)),
                       on_alarm=on_alarm, clock=clock)
