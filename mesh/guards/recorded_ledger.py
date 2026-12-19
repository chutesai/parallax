"""The guard ledger as a function of the record chain (sealed `update_guards.recorded_ledger`).

Without this key a home's reputation ledger and new-identity ramp read the wall clock and depend on the
order in which the home happened to close rounds of different fragments. Neither is in any record, so
nobody outside the home can say what weight an identity should have had in a given round, and a home that
takes a fragment over cannot rebuild what its predecessor held.

With the key sealed the ledger has no input that is not in a signed record:

  * EVENTS. A committed record of fragment g, version u is one event per identity and kind: `r` when the
    record holds a refusal of the identity that the rule counts (a `rejected:guard_*` row that is not a
    retry and not a quarantine refusal; `nonfinite`, `bounds`, `malformed`, `auth_failed`; a reference
    machine strike named in the record's statistics, `guard.ref.<node>` = how many: `x01`, `x02`, ...,
    each its own round), `a` when an UPDATE record accepted an offer of the identity. A FINAL record is no event. Nothing else enters the ledger: a
    refusal that is in no record does not count.
  * TIME. Every record carries the ledger time its home stamped on the round, `guard.t_ms`: the home's
    clock, forced above every time the home had stamped or ingested. All expiry is by this signed time.
  * WHAT A ROUND READ. Every record carries the frontier its merge read: per fragment the newest version
    whose record the home's ledger held when the round was stamped (`guard.upto.<fragment>`). The ledger
    a round reads is exactly the events of the records inside that frontier.
  * THE RULE. For an identity, at ledger time T, over a set of events:
      - the ramp position: the number of distinct versions among its `a` events, at most the sealed ramp
        length (one credit per version number whatever the fragment, as before);
      - the reputation: the home's own tracker (`mesh/guards/reputation.py`, the same class, nothing
        re-implemented) fed the `r` and `a` events of the last `horizon` (the sealed window plus the
        sealed quarantine time; everything when the window is 0) in the order (time, fragment, version,
        refusals before `a`), each at its own time and under its version as the round id, then read at T.
    The result is a pure function of (sealed policy, records inside the frontier, T): `read_ledger`.

The home (`RecordedGuardLedger`) and both independent checkers (`RecordedLedgerIndex`) call the same
`read_ledger`. A successor home holds the union of what it ingested: its own records, the records it
replayed, the ledger state of the checkpoint it adopted from, and the records its predecessor's last
frontier names (fetched from the relays at adoption).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from mesh.guards.reputation import GuardReputationTracker

STAT_T = "guard.t_ms"
STAT_UPTO = "guard.upto."
STAT_REF = "guard.ref."

_ACCEPTED = "accepted"
_KIND_UPDATE = "UPDATE"
_REASON_FINAL = "final"
_UNCOUNTED_PREFIXES = ("guard_retry_", "guard_quarantined")
_COUNTED_PLAIN = frozenset({"nonfinite", "bounds", "malformed", "auth_failed"})

Event = tuple[int, int, int, str]          # (ledger time ms, fragment, version, "r" | "a")


@dataclass(frozen=True)
class LedgerRead:
    ramp_rounds: int
    weight_scale: float
    quarantined: bool
    action: str


def refusal_is_counted(disposition: Any) -> bool:
    """Whether a contributor row's disposition is a refusal the reputation rule counts."""
    d = str(disposition)
    if not d.startswith("rejected:"):
        return False
    kind = d.split("rejected:", 1)[1].split(":", 1)[0]
    if kind.startswith(_UNCOUNTED_PREFIXES):
        return False
    return kind.startswith("guard_") or kind in _COUNTED_PLAIN


def horizon_ms(policy: Any) -> int | None:
    window = max(0, int(getattr(policy, "reputation_window_s", 0)))
    if window <= 0:
        return None
    return (window + max(1, int(getattr(policy, "quarantine_duration_s", 900)))) * 1000


def record_stamp(record: Any) -> tuple[int | None, dict[int, int]]:
    """(the ledger time a record carries or None, the frontier its merge read)."""
    stats = getattr(record, "stats", None)
    if not isinstance(stats, Mapping):
        return None, {}
    t = stats.get(STAT_T)
    upto = {}
    for k, v in stats.items():
        if str(k).startswith(STAT_UPTO):
            try:
                upto[int(str(k)[len(STAT_UPTO):])] = int(v)
            except ValueError:
                continue
    return (None if t is None else int(t)), upto


def record_events(record: Any) -> tuple[dict[str, set[str]], dict[str, int]]:
    """(identity -> the kinds of event this record is for it, identity -> reference strikes it names)."""
    out: dict[str, set[str]] = {}
    refs: dict[str, int] = {}
    if bool(getattr(record, "final", False)) or str(getattr(record, "reason", "")) == _REASON_FINAL:
        return out, refs
    update = str(getattr(record, "kind", "")) == _KIND_UPDATE
    for c in getattr(record, "contributors", ()) or ():
        nid = str(int(getattr(c, "node_id", 0)))
        disp = str(getattr(c, "disposition", ""))
        if disp == _ACCEPTED and update:
            out.setdefault(nid, set()).add("a")
        elif refusal_is_counted(disp):
            out.setdefault(nid, set()).add("r")
    stats = getattr(record, "stats", None)
    if isinstance(stats, Mapping):
        for k, v in stats.items():
            if str(k).startswith(STAT_REF) and float(v or 0.0) >= 1.0:
                nid = str(k)[len(STAT_REF):]
                n_ref = min(64, int(float(v)))
                for k_ref in range(1, n_ref + 1):
                    out.setdefault(nid, set()).add(f"x{k_ref:02d}")
                refs[nid] = refs.get(nid, 0) + n_ref
    return out, refs


def read_ledger(policy: Any, events: Iterable[Event], t_ms: int) -> LedgerRead:
    """THE RULE (module docstring): one identity's ramp position and reputation at ledger time `t_ms`
    from its events (already limited to the records inside the frontier of the round that reads)."""
    evs = sorted(set(events), key=lambda e: (e[0], e[1], e[2], 1 if e[3] == "a" else 0, e[3]))
    r_max = max(0, int(getattr(policy, "young_ramp_rounds", 0)))
    ramp = min(r_max, len({e[2] for e in evs if e[3] == "a"}))
    if not bool(getattr(policy, "reputation_enabled", True)) or not any(e[3] != "a" for e in evs):
        return LedgerRead(ramp, 1.0, False, "normal")
    hz = horizon_ms(policy)
    tracker = GuardReputationTracker(policy, clock_ms=lambda: int(t_ms))
    for t, _g, u, kind in evs:
        if hz is not None and t < int(t_ms) - hz:
            continue
        if kind == "r":
            tracker.record_rejection("x", round_id=int(u), reason="guard", now_ms=int(t))
        elif kind.startswith("x"):
            # a reference machine strike: each its own round, as the home counts them
            tracker.record_rejection("x", round_id=int(u) * 1000 + int(kind[1:]), reason="guard_reference", now_ms=int(t), dedup_round=False)
        else:
            tracker.record_acceptance("x", round_id=int(u), now_ms=int(t))
    st = tracker.status("x", now_ms=int(t_ms))
    return LedgerRead(ramp, float(st.weight_scale), bool(st.quarantined), str(st.action))


class RecordedGuardLedger:
    """The home's side: what it ingested, the stamp of each round, and reads through `read_ledger`."""

    def __init__(self, policy: Any, *, clock_ms: Any = None) -> None:
        import time as _time

        self.policy = policy
        self._clock_ms = clock_ms or (lambda: int(_time.time() * 1000))
        self._upto: dict[int, int] = {}
        self._events: dict[str, dict[Event, int]] = {}      # identity -> event -> ingest index
        self._ramp: dict[str, dict[int, int]] = {}          # identity -> accepted version -> ingest index (first ramp-length many)
        self._n = 0                                         # ingest index of the next ingested record
        self._last_t = 0
        self._stamps: dict[tuple[int, int], tuple[int, dict[int, int], int]] = {}   # (fragment, version) -> (t, frontier, n)
        self._read_cache: dict[tuple[int, int, str], LedgerRead] = {}
        self.pending_reference: dict[str, int] = {}
        self.gaps = 0

    # -- stamps --------------------------------------------------------------------------------------

    def begin_round(self, fragment_id: int, version: int) -> tuple[int, dict[int, int]]:
        """A fresh stamp for the round that will become `version` of the fragment: the ledger time and
        the frontier every read of this round uses."""
        key = (int(fragment_id), int(version))
        t = max(int(self._clock_ms()), self._last_t + 1)
        self._last_t = t
        self._stamps[key] = (t, dict(self._upto), self._n)
        for k in [k for k in self._read_cache if k[0] == key[0] and k[1] == key[1]]:
            self._read_cache.pop(k, None)
        while len(self._stamps) > 4096:
            self._stamps.pop(next(iter(self._stamps)))
        return t, dict(self._upto)

    def stamp(self, fragment_id: int, version: int) -> tuple[int, dict[int, int], int]:
        key = (int(fragment_id), int(version))
        if key not in self._stamps:
            self.begin_round(*key)
        return self._stamps[key]

    def stamp_stats(self, fragment_id: int, version: int) -> dict[str, float]:
        """What the record of this round carries: the time, the frontier, pending reference strikes."""
        t, upto, _n = self.stamp(fragment_id, version)
        out = {STAT_T: float(t)}
        for g, u in sorted(upto.items()):
            if int(u) > 0:
                out[f"{STAT_UPTO}{int(g)}"] = float(int(u))
        for nid, n in sorted(self.pending_reference.items()):
            if n > 0 and str(nid).isdigit():
                out[f"{STAT_REF}{nid}"] = float(n)
        return out

    def read(self, fragment_id: int, version: int, identity: str) -> LedgerRead:
        key = (int(fragment_id), int(version), str(identity))
        hit = self._read_cache.get(key)
        if hit is not None:
            return hit
        t, _upto, n = self.stamp(fragment_id, version)
        sid = str(identity)
        ramp_n = sum(1 for idx in (self._ramp.get(sid) or {}).values() if idx < n)
        r_max = max(0, int(getattr(self.policy, "young_ramp_rounds", 0)))
        evs = [e for e, idx in (self._events.get(sid) or {}).items() if idx < n]
        got = read_ledger(self.policy, evs, t)
        # the ramp is kept apart from the reputation events (those are pruned by the horizon)
        out = LedgerRead(min(r_max, ramp_n), got.weight_scale, got.quarantined, got.action)
        self._read_cache[key] = out
        while len(self._read_cache) > 65536:
            self._read_cache.pop(next(iter(self._read_cache)))
        return out

    # -- ingestion -----------------------------------------------------------------------------------

    def ingest_record(self, fragment_id: int, record: Any) -> bool:
        """Enter a committed record (this home's own, a replayed one, one fetched for the ledger). A
        version at or below what is held of the fragment is skipped. Returns whether it was entered."""
        g, u = int(fragment_id), int(getattr(record, "version", 0))
        held = int(self._upto.get(g, 0))
        if u <= held:
            return False
        if u != held + 1:
            self.gaps += 1
        t, _upto = record_stamp(record)
        t = 0 if t is None else int(t)
        events, refs = record_events(record)
        idx = self._n
        self._n += 1
        self._upto[g] = u
        self._last_t = max(self._last_t, t)
        r_max = max(0, int(getattr(self.policy, "young_ramp_rounds", 0)))
        for sid, kinds in events.items():
            per = self._events.setdefault(sid, {})
            for kind in sorted(kinds):
                per.setdefault((t, g, u, kind), idx)
            if "a" in kinds:
                ramp = self._ramp.setdefault(sid, {})
                if u not in ramp and len(ramp) < max(1, r_max):
                    ramp[u] = idx
        for sid, n in refs.items():
            left = int(self.pending_reference.get(sid, 0)) - int(n)
            if left > 0:
                self.pending_reference[sid] = left
            else:
                self.pending_reference.pop(sid, None)
        self._prune()
        return True

    def note_reference_strike(self, identity: str) -> None:
        sid = str(identity)
        self.pending_reference[sid] = min(64, int(self.pending_reference.get(sid, 0)) + 1)

    def _prune(self) -> None:
        hz = horizon_ms(self.policy)
        if hz is None or self._n % 64:
            return
        cutoff = self._last_t - hz - 600_000        # a round stamped a while ago may still read
        for sid in list(self._events):
            per = self._events[sid]
            old = [e for e in per if e[0] < cutoff]
            for e in old:
                del per[e]
            if not per:
                del self._events[sid]

    # -- state ---------------------------------------------------------------------------------------

    def frontier(self) -> dict[int, int]:
        return dict(self._upto)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "v": 1,
            "upto": {str(g): int(u) for g, u in sorted(self._upto.items())},
            "last_t": int(self._last_t),
            # per record once: [time, fragment, version, {kind: [identities]}]
            "records": self._events_by_record(),
            "ramp": {sid: sorted(int(u) for u in ramp) for sid, ramp in sorted(self._ramp.items()) if ramp},
        }

    def _events_by_record(self) -> list[list[Any]]:
        by_rec: dict[tuple[int, int, int], dict[str, list[str]]] = {}
        for sid, per in self._events.items():
            for (t, g, u, kind) in per:
                by_rec.setdefault((int(t), int(g), int(u)), {}).setdefault(str(kind), []).append(str(sid))
        return [[t, g, u, {k: sorted(v) for k, v in sorted(kinds.items())}] for (t, g, u), kinds in sorted(by_rec.items())]

    def load_state_dict(self, data: Mapping[str, Any] | None, *, merge: bool = False) -> None:
        """The ledger another home (or this one, earlier) held: its events join what is held here, and its
        frontier says which records they stand for."""
        if not isinstance(data, Mapping) or not isinstance(data.get("upto"), Mapping):
            return
        if not merge:
            self._upto.clear()
            self._events.clear()
            self._ramp.clear()
            self._stamps.clear()
        self._read_cache.clear()
        idx = self._n
        self._n += 1
        r_max = max(0, int(getattr(self.policy, "young_ramp_rounds", 0)))
        for g, u in data["upto"].items():
            self._upto[int(g)] = max(int(u), int(self._upto.get(int(g), 0)))
        self._last_t = max(self._last_t, int(data.get("last_t", 0) or 0))
        for row in (data.get("records") or ()):
            if len(row) != 4 or not isinstance(row[3], Mapping):
                continue
            for kind, sids in row[3].items():
                for sid in sids:
                    self._events.setdefault(str(sid), {}).setdefault((int(row[0]), int(row[1]), int(row[2]), str(kind)), idx)
        for sid, versions in (data.get("ramp") or {}).items():
            ramp = self._ramp.setdefault(str(sid), {})
            for u in versions:
                if int(u) not in ramp and len(ramp) < max(1, r_max):
                    ramp[int(u)] = idx


class RecordedLedgerIndex:
    """A checker's side: every record of a run, and the ledger any one of them read (`read_ledger` over
    the records inside that record's frontier)."""

    def __init__(self, policy: Any, records_by_fragment: Mapping[int, Sequence[Any]]) -> None:
        self.policy = policy
        self.t_of: dict[tuple[int, int], int | None] = {}
        self.upto_of: dict[tuple[int, int], dict[int, int]] = {}
        self.max_version: dict[int, int] = {}
        self.reference: dict[str, int] = {}
        self._events: dict[str, list[Event]] = {}
        self._final: set[tuple[int, int]] = set()
        self._cache: dict[tuple[int, int, int], LedgerRead] = {}
        for g, recs in records_by_fragment.items():
            for rec in recs:
                u = int(rec.version)
                t, upto = record_stamp(rec)
                if bool(getattr(rec, "final", False)) or str(getattr(rec, "reason", "")) == _REASON_FINAL:
                    self._final.add((int(g), u))
                self.t_of[(int(g), u)] = t
                self.upto_of[(int(g), u)] = upto
                self.max_version[int(g)] = max(u, self.max_version.get(int(g), 0))
                events, refs = record_events(rec)
                for sid, kinds in events.items():
                    for kind in kinds:
                        self._events.setdefault(sid, []).append((int(t or 0), int(g), u, kind))
                for sid, n in refs.items():
                    self.reference[sid] = self.reference.get(sid, 0) + int(n)

    def read(self, fragment_id: int, version: int, node_id: int) -> LedgerRead:
        """What the sealed rule gives the identity in the round that became `version` of the fragment."""
        key = (int(fragment_id), int(version))
        hit = self._cache.get((key[0], key[1], int(node_id)))
        if hit is not None:
            return hit
        upto = self.upto_of.get(key) or {}
        t = int(self.t_of.get(key) or 0)
        evs = [e for e in self._events.get(str(int(node_id)), ()) if e[2] <= int(upto.get(e[1], 0))]
        out = read_ledger(self.policy, evs, t)
        self._cache[(key[0], key[1], int(node_id))] = out
        return out

    def frontier_faults(self, holder_of: Mapping[tuple[int, int], str] | None = None) -> list[tuple[int, int, str, str, str]]:
        """Records whose stamp the chain does not allow: (fragment, version, kind, expected, actual).

          * `guard_ledger_fields_missing`: a record that is not FINAL carries no ledger time;
          * `guard_ledger_time_not_increasing`: a version's time is not above its predecessor's;
          * `guard_ledger_frontier_not_allowed`: the frontier does not hold exactly the fragment's own
            earlier versions; names a version that does not exist; or names a record stamped at or after
            this one. And, when `holder_of` says which home signed each record, for a record whose
            predecessor on the same fragment was signed by the SAME home:
              - it reads less of some fragment than that predecessor did (a ledger only grows, and a home
                that starts again reads what its last record had read: the adoption fails otherwise);
              - it leaves out a record this home had stamped on another fragment before it stamped that
                predecessor, other than the newest such record (rounds of different fragments close side
                by side: the newest may not have been committed when the predecessor was stamped).
            The first record a home writes for a fragment (a takeover) says what that home holds; it may
            be less than its predecessor held."""
        out: list[tuple[int, int, str, str, str]] = []
        for (g, u), t in sorted(self.t_of.items()):
            if t is None:
                if (g, u) not in self._final:
                    out.append((g, u, "guard_ledger_fields_missing", "guard.t_ms (the ledger time of the round)", "absent"))
                continue
            prev = self.t_of.get((g, u - 1))
            if prev is not None and t <= prev:
                out.append((g, u, "guard_ledger_time_not_increasing", f"above {prev}", str(t)))
            upto = self.upto_of.get((g, u)) or {}
            if int(upto.get(g, 0)) != u - 1:
                out.append((g, u, "guard_ledger_frontier_not_allowed", f"its own fragment up to version {u - 1}", str(upto.get(g, 0))))
            for g2, u2 in sorted(upto.items()):
                if g2 == g:
                    continue
                if u2 > self.max_version.get(g2, 0):
                    out.append((g, u, "guard_ledger_frontier_not_allowed",
                                f"fragment {g2} at most version {self.max_version.get(g2, 0)}", str(u2)))
                    continue
                t2 = self.t_of.get((g2, u2))
                if t2 is not None and t2 >= t:
                    out.append((g, u, "guard_ledger_frontier_not_allowed",
                                f"records stamped before {t}", f"fragment {g2} version {u2} stamped {t2}"))
        if holder_of:
            own: dict[str, dict[int, list[tuple[int, int]]]] = {}
            for (g, u), t in self.t_of.items():
                h = holder_of.get((g, u))
                if h is not None and t is not None:
                    own.setdefault(str(h), {}).setdefault(g, []).append((int(t), u))
            for (g, u), t in sorted(self.t_of.items()):
                h = holder_of.get((g, u))
                t_prev = self.t_of.get((g, u - 1))
                if h is None or t is None or t_prev is None or str(holder_of.get((g, u - 1))) != str(h):
                    continue
                upto = self.upto_of.get((g, u)) or {}
                for g2, u2 in sorted((self.upto_of.get((g, u - 1)) or {}).items()):
                    if g2 != g and int(upto.get(g2, 0)) < int(u2):
                        out.append((g, u, "guard_ledger_frontier_not_allowed",
                                    f"fragment {g2} at least version {u2} (what this home's previous record of fragment {g} read)",
                                    str(upto.get(g2, 0))))
                for g2, rows in sorted(own.get(str(h), {}).items()):
                    if g2 == g:
                        continue
                    newest = max((u2 for (t2, u2) in rows if t2 < t_prev), default=0)
                    if int(upto.get(g2, 0)) < newest - 1:
                        out.append((g, u, "guard_ledger_frontier_not_allowed",
                                    f"fragment {g2} at least version {newest - 1} (home {h} had stamped version {newest} there "
                                    f"before its previous record of fragment {g})", str(upto.get(g2, 0))))
        return out
