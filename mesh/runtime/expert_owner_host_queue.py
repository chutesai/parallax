"""Per-expert queues and fold windows of an owner slot (EXPERT_AGG_DESIGN.md, section 3.1).

Without this an owner slot hands every evidence row to the kit's inbox the
moment it arrives, and the kit folds an expert as soon as a sealed number of
rows is present: an expert many learners route to gets a new version every
few seconds, each one pulled by every learner that routes to it.

The previous production run folded an expert once per fold WINDOW with every
row that had arrived (``FederatedHeadEvidenceInbox.activate_window`` and
``take_multi``, counted on the fleet's token clock).  This module is that
window for an owner slot, on wall time: verified rows wait here, one newest
row per sender and expert, and an expert's rows are handed to the kit
together when its window closes:

* ``window_s`` after the first row entered the expert's empty queue, or
* earlier, when ``rows`` rows are waiting,
* never sooner than ``min_interval_s`` after the expert's previous release,
* at most ``max_rows`` rows at a time, in ascending sender id (the order the
  kit's inbox returns and the order of the fold's additions); the rest wait
  for the next window.

Selected only by sealed keys in the expert profile's environment map; with
none of them present nothing here is constructed.  What a window contains is
recorded in the slot's journal as before; when it closed is not an input of
any fold.
"""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

SEALED_WINDOW_S = "MESH_EVL_OWNER_HOST_WINDOW_S"
SEALED_WINDOW_ROWS = "MESH_EVL_OWNER_HOST_WINDOW_ROWS"
SEALED_WINDOW_MIN_INTERVAL_S = "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S"
SEALED_WINDOW_MAX_ROWS = "MESH_EVL_OWNER_HOST_WINDOW_MAX_ROWS"
# Seconds over which the FIRST releases of a slot's experts are spread, by a hash of the expert's name
# (absent or 0: as before, the first window is 0.5 to 1.0 of the window and a full count closes it at
# once).  Measured need (an unpublished measurement): with 180 s between an
# expert's folds every expert of every slot folded in the same minute and none in the next.  With this
# sealed to the minimum interval an expert's first release waits for its share of that interval, and
# since no expert folds sooner than the interval after its last fold, the spread stays.
SEALED_WINDOW_STAGGER_S = "MESH_EVL_OWNER_HOST_WINDOW_STAGGER_S"
# The previous production run clocked an expert's window by FLEET TOKENS (1.5 billion a window), not by
# seconds.  With this sealed (an integer above 0), ``MESH_EVL_OWNER_HOST_WINDOW_S`` stands for that many
# fleet tokens: the window, the minimum interval and the stagger keep their sealed proportions and run
# on the committed grant counters of the control store (``mesh.data.clock.read_fleet_token_clock``, the
# clock the learning rate schedule uses), read by the owner host, which is a trusted host with the
# control store at hand.  While no tokens are served no window closes.  Absent: seconds, as before.
SEALED_WINDOW_TOKENS = "MESH_EVL_OWNER_HOST_WINDOW_TOKENS"
SEALED_KEYS = (SEALED_WINDOW_S, SEALED_WINDOW_ROWS, SEALED_WINDOW_MIN_INTERVAL_S, SEALED_WINDOW_MAX_ROWS,
               SEALED_WINDOW_STAGGER_S, SEALED_WINDOW_TOKENS)


@dataclass(frozen=True)
class WindowPolicy:
    window_s: float
    rows: int
    min_interval_s: float
    max_rows: int
    stagger_s: float = 0.0
    window_tokens: int = 0

    @property
    def queue_cap(self) -> int:
        return 4 * max(1, self.max_rows)


def sealed_window_policy(env: Mapping[str, Any] | None, *, contributor_cap: int = 0) -> WindowPolicy | None:
    """The window policy the expert profile seals, or None when it seals none.

    ``contributor_cap`` is the fold's sealed contributor cap (0: none); a window never hands
    the kit more rows than that, because the kit would drop the surplus."""
    env = env or {}
    raw = str(env.get(SEALED_WINDOW_S, "") or "").strip()
    if not raw:
        for name in SEALED_KEYS:
            if str(env.get(name, "") or "").strip():
                raise ValueError(f"{name} is sealed without {SEALED_WINDOW_S}")
        return None
    window_s = float(raw)
    if not window_s > 0.0:
        raise ValueError(f"{SEALED_WINDOW_S} must be positive")

    def _num(name: str, default: float) -> float:
        text = str(env.get(name, "") or "").strip()
        return float(text) if text else float(default)

    cap = int(contributor_cap) if int(contributor_cap) > 0 else 32
    max_rows = int(_num(SEALED_WINDOW_MAX_ROWS, cap))
    if max_rows < 1:
        raise ValueError(f"{SEALED_WINDOW_MAX_ROWS} must be at least 1")
    if int(contributor_cap) > 0:
        max_rows = min(max_rows, int(contributor_cap))
    rows = int(_num(SEALED_WINDOW_ROWS, max_rows))
    if rows < 1:
        raise ValueError(f"{SEALED_WINDOW_ROWS} must be at least 1")
    min_interval_s = _num(SEALED_WINDOW_MIN_INTERVAL_S, window_s)
    if min_interval_s < 0.0:
        raise ValueError(f"{SEALED_WINDOW_MIN_INTERVAL_S} must not be negative")
    stagger_s = _num(SEALED_WINDOW_STAGGER_S, 0.0)
    if stagger_s < 0.0:
        raise ValueError(f"{SEALED_WINDOW_STAGGER_S} must not be negative")
    window_tokens = _num(SEALED_WINDOW_TOKENS, 0.0)
    if window_tokens < 0.0 or window_tokens != int(window_tokens):
        raise ValueError(f"{SEALED_WINDOW_TOKENS} must be a whole number of tokens, not negative")
    return WindowPolicy(window_s=window_s, rows=min(rows, max_rows), min_interval_s=min_interval_s, max_rows=max_rows,
                        stagger_s=stagger_s, window_tokens=int(window_tokens))


class FleetTokenWindowClock:
    """The clock of a token-clocked window queue: the fleet's served tokens, scaled so that
    ``window_tokens`` tokens are ``window_s`` units (the queue's other sealed values keep their
    proportions).  The control store is read at most once per ``poll_s``; a failed read keeps the last
    value (the clock never runs backwards and never runs on wall time)."""

    def __init__(self, store: Any, run_object: Mapping[str, Any], *, window_tokens: int, window_s: float,
                 poll_s: float = 1.0, wall: Callable[[], float] = time.monotonic) -> None:
        from mesh.control import canon_corpus_policy as _ccp
        from mesh.control import schema as _schema

        if int(window_tokens) <= 0:
            raise ValueError("window_tokens must be positive")
        self._store = store
        self._partition = _schema.Partition(str(run_object["run_id"]), "grants")
        self._shards = int(_ccp.grant_shard_count(dict(run_object)))
        self._scale = float(window_s) / float(int(window_tokens))
        self._poll_s = float(poll_s)
        self._wall = wall
        self._lock = threading.Lock()
        self._read_at: float | None = None
        self.tokens = 0
        self.reads = 0
        self.read_errors = 0
        self.last_error = ""

    def __call__(self) -> float:
        with self._lock:
            t = self._wall()
            if self._read_at is None or t - self._read_at >= self._poll_s:
                self._read_at = t
                try:
                    from mesh.data.clock import read_fleet_token_clock

                    served = int(read_fleet_token_clock(self._store, self._partition, shard_count=self._shards)["served"])
                    self.tokens = max(self.tokens, served)
                    self.reads += 1
                except Exception as exc:  # noqa: BLE001 - an absent or unreadable clock stops the windows, nothing else
                    self.read_errors += 1
                    self.last_error = repr(exc)[:200]
            return self.tokens * self._scale

    def summary(self) -> dict[str, Any]:
        return {"fleet_tokens": int(self.tokens), "reads": int(self.reads), "read_errors": int(self.read_errors),
                "last_error": self.last_error, "window_units_per_token": self._scale}


def stagger_fraction(wire_key: str) -> float:
    """Where in its first window an expert starts, by a hash of its name: in [0.5, 1.0)."""
    h = int.from_bytes(hashlib.blake2b(str(wire_key).encode("utf-8"), digest_size=4).digest(), "big")
    return 0.5 + 0.5 * (h / float(1 << 32))


def first_release_share(wire_key: str) -> float:
    """The share of the sealed stagger an expert's first release waits for: in [0, 1)."""
    h = int.from_bytes(hashlib.blake2b(b"first release " + str(wire_key).encode("utf-8"), digest_size=4).digest(), "big")
    return h / float(1 << 32)


@dataclass
class _Row:
    sender: int
    base_version: int
    sequence: int
    ident: str
    item: Any
    entered: float


class ExpertWindowQueue:
    """The rows of one owner slot that wait for their expert's window.  Thread safe: rows are put
    by the relay client's thread and taken by the worker's loop."""

    def __init__(self, policy: WindowPolicy, *, now: Callable[[], float] = time.monotonic) -> None:
        self.policy = policy
        self._now = now
        self._lock = threading.Lock()
        self._rows: dict[str, dict[int, _Row]] = {}       # wire_key -> sender -> row
        self._opened: dict[str, float] = {}                # wire_key -> when its queue stopped being empty
        self._last_release: dict[str, float] = {}
        self._first_window_done: set[str] = set()
        self.stats = {
            "rows_queued": 0, "rows_replaced_by_the_senders_newer_row": 0, "rows_older_than_the_senders_queued_row": 0,
            "rows_dropped_at_the_cap": 0, "duplicates_while_queued": 0,
            "windows_closed_by_time": 0, "windows_closed_by_count": 0, "rows_released": 0,
            "rows_left_for_the_next_window": 0,
        }
        self.released_sizes: list[int] = []

    # -- intake -----------------------------------------------------------
    def put(self, wire_key: str, *, sender: int, base_version: int, sequence: int, ident: str, item: Any) -> str:
        """Queue one verified row.  Returns ``queued``, ``duplicate`` (this very row is already
        waiting) or ``stale`` (the sender's waiting row for this expert is newer)."""
        wk = str(wire_key)
        t = self._now()
        with self._lock:
            rows = self._rows.setdefault(wk, {})
            held = rows.get(int(sender))
            if held is not None:
                if held.ident == str(ident):
                    self.stats["duplicates_while_queued"] += 1
                    return "duplicate"
                if (int(base_version), int(sequence)) <= (held.base_version, held.sequence):
                    self.stats["rows_older_than_the_senders_queued_row"] += 1
                    return "stale"
                # One newest row per sender and expert, as in the kit's inbox.  The window the
                # replaced row was waiting in stays open: its place in the queue is kept.
                self.stats["rows_replaced_by_the_senders_newer_row"] += 1
                rows[int(sender)] = _Row(int(sender), int(base_version), int(sequence), str(ident), item, held.entered)
                self.stats["rows_queued"] += 1
                return "queued"
            if len(rows) >= self.policy.queue_cap:
                oldest = min(rows.values(), key=lambda r: (r.entered, r.sender))
                del rows[oldest.sender]
                self.stats["rows_dropped_at_the_cap"] += 1
            if not rows:
                self._opened[wk] = t
            rows[int(sender)] = _Row(int(sender), int(base_version), int(sequence), str(ident), item, t)
            self.stats["rows_queued"] += 1
            return "queued"

    # -- windows ----------------------------------------------------------
    def _close_reason(self, wk: str, t: float) -> str:
        rows = self._rows.get(wk)
        if not rows:
            return ""
        last = self._last_release.get(wk)
        if last is not None and t - last < self.policy.min_interval_s:
            return ""
        if (self.policy.stagger_s > 0.0 and wk not in self._first_window_done
                and t - self._opened.get(wk, t) < self.policy.stagger_s * first_release_share(wk)):
            return ""
        if len(rows) >= self.policy.rows:
            return "count"
        span = self.policy.window_s
        if wk not in self._first_window_done:
            span *= stagger_fraction(wk)
        if t - self._opened.get(wk, t) >= span:
            return "time"
        return ""

    def due(self) -> list[str]:
        """Experts whose window has closed, the longest waiting first."""
        t = self._now()
        with self._lock:
            ready = [wk for wk in self._rows if self._close_reason(wk, t)]
            ready.sort(key=lambda wk: (self._opened.get(wk, t), wk))
            return ready

    def take(self, wire_key: str) -> list[Any]:
        """Close the expert's window: its waiting rows (at most ``max_rows``, the longest waiting
        senders first) in ascending sender id.  Empty when the window is not due."""
        wk = str(wire_key)
        t = self._now()
        with self._lock:
            reason = self._close_reason(wk, t)
            if not reason:
                return []
            rows = self._rows[wk]
            chosen = sorted(rows.values(), key=lambda r: (r.entered, r.sender))[: self.policy.max_rows]
            for r in chosen:
                del rows[r.sender]
            chosen.sort(key=lambda r: r.sender)
            self.stats[f"windows_closed_by_{reason}"] += 1
            self.stats["rows_released"] += len(chosen)
            self.stats["rows_left_for_the_next_window"] += len(rows)
            self.released_sizes.append(len(chosen))
            del self.released_sizes[:-4096]
            self._last_release[wk] = t
            self._first_window_done.add(wk)
            if rows:
                self._opened[wk] = min(r.entered for r in rows.values())
            else:
                self._rows.pop(wk, None)
                self._opened.pop(wk, None)
            return [r.item for r in chosen]

    # -- views ------------------------------------------------------------
    def held_idents(self) -> frozenset[str]:
        with self._lock:
            return frozenset(r.ident for rows in self._rows.values() for r in rows.values())

    def waiting(self) -> int:
        with self._lock:
            return sum(len(rows) for rows in self._rows.values())

    def summary(self) -> dict[str, Any]:
        with self._lock:
            sizes = sorted(self.released_sizes)
            out: dict[str, Any] = dict(self.stats)
            out.update({
                "window_s": self.policy.window_s, "rows": self.policy.rows,
                "min_interval_s": self.policy.min_interval_s, "max_rows": self.policy.max_rows,
                "rows_waiting": sum(len(rows) for rows in self._rows.values()),
                "experts_waiting": len(self._rows),
                "rows_per_window_p50": sizes[len(sizes) // 2] if sizes else 0,
                "rows_per_window_max": sizes[-1] if sizes else 0,
            })
            return out
