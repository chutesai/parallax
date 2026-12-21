"""The continuation: replaying ON from an audit reset through the ordinary windows that follow it.

Sealed `update_guards.spot_continuation: true` (with `spot_data_span` and `spot_audit_every`). PROOF-ONLY.

WHY. A learner performs its audit reset itself, so it knows its audit windows; a cheat that is honest
exactly there is never found by them. But after a reset the learner's whole trunk-side state is a function
of public values: the reset state, the batches (signed spans over the data authority's grants), the rate of
each step, the published versions it installed and WHEN it installed each, and the ordered kernels. So a
validator can go on replaying after the audit window, for a number of windows it draws privately, and judge
every ordinary offer on the way exactly. The learner cannot know whether, or how far, it is being followed.

WHAT IS NOT DETERMINED BY PUBLIC VALUES, and what is done about each source:

  the step after which a published version was installed   signed (journal `i`)
  the step at which a fragment's window was captured       signed (journal `b`, with the offer id)
  the learning rate of each step (fleet token clock)       signed (journal `l`; refused above the sealed peak)
  the batches of steps no offer's own span covers          signed (journal `x`, `y`)
  the expert versions installed and when                   signed (journal `k`); the validator obtains them
  what the home decided about an offer                     public: the committed record's rows
  a window whose record came before its offer was handed   signed (the install's fourth element)
  to the send lane (banked whole into the residual)
  a send the relay refused, an offer withdrawn or          NOT replayed: the learner's journal BREAKS and the
  re-captured, a window banked AFTER its offer was         learner anchors itself again (a reset nobody
  dispatched, a hydrate, a re-warm, a seal,                selected) before it offers anything else. A break
  an uplink throttle that suppressed a forced debt lane,   costs the learner one reset; it buys a cheat
  an install forced inside a window                        nothing, because every offer must be anchored or
                                                           chained (rule below)
  thread timing inside the learner                         the journal is closed step by step on the trainer
                                                           thread; the order of the residual's updates for
                                                           one offer is fixed by the learner's own protocol
                                                           (scale at dispatch, debit, the record's credit,
                                                           the fold at the install)
  debt ages and leak streaks carried across a reset        cleared by the reset when this key is sealed

THE RULE. With the key sealed every accepted offer of a non-router fragment is one of
  (a) an AUDIT offer: a valid marker (selected by a record's beacon, or version 0: the learner anchored
      itself), judged exactly from the reset state;
  (b) a CHAINED offer: its span carries the segment `c` below, judged exactly by a replay from the anchor
      it names; a mismatch K windows after the anchor is as much a mismatch as at the anchor;
  (c) neither: a mismatch by rule (`offer_neither_anchored_nor_chained`).
An owed audit (rule OWED of spot_audit) stays owed.

THE SEGMENT (inside the canonical span text, key `c`; integers and lower-case hex only):

    {"a": A,          the first step of the anchor window (the reset happened before step A)
     "p": P,          this segment tells steps P+1 .. T, T = the offer's boundary step (span s + n - 1);
                      P is A-1 or the boundary step of an offer of this chain the learner knows was ACCEPTED
     "h": D(P), "g": D(T)    the running digest of the journal (32 hex each)
     "i": [[step, fragment, version], ...]     installed after `step` (P <= step < T), before the next step; a
                                               fourth element 1: the window captured on the old version had not
                                               been handed to the send lane when the record came (it was banked
                                               into the residual whole, never offered); 2: it had been handed
                                               over and was still on its way when a record that does not name it
                                               came (the dispatch's scale stands, then the window is banked)
     "b": [[step, fragment, offer id], ...]    captured after `step` (P < step <= T)
     "l": [[rate bits, steps], ...]            the rates of steps P+1 .. T as runs
     "x": [span entries], "y": digest          the batches of steps P+1 .. s-1 (absent when P+1 >= s)
     "k": [[step, layer, expert, base version, scale version, 16 hex], ...]   expert versions installed
                                               after `step` (P <= step < T); the hex is the installed
                                               state's checksum as the learner's runtime holds it; a seventh
                                               element: the learner's step at which the evidence row this
                                               install consumed was captured (mesh/guards/spot_experts.py)
     "e": [[step, layer, expert], ...]         evidence of that expert captured after `step` (P <= step < T, as `k`:
                                               the expert client's boundary runs after the trunk's, so it is closed
                                               into the next step's line; within a boundary: installs, then captures):
                                               WHEN a learner copies a head as evidence follows the publisher's
                                               backlog and wall time; the install that later consumes the row
                                               moves the adapter anchors to the head as it was then
     "v": [[layer, expert, base version, scale version, 16 hex], ...]         only when the span starts at A: the expert
                                               versions held at the reset that are not the genesis ones (the
                                               marker's expert digest is over all of them)}

    D(A-1) = SHA-256(domain | run | node | incarnation | A | the marker's integers)[:16]
    D(t)   = SHA-256(D(t-1) | canonical JSON [t, installs after t-1, experts after t-1, batch digest of t,
                                               rate bits of t, captures after t])[:16]

The learner side is `Journal` (driven by the wrappers of `mesh/guards/spot_window.py`); the validator side
is `ChainReplay`, which drives the REAL `TrunkLearner` of the replay stack (`spot_stack.RunStack`): the
learner's own capture, encoder, residual accounting, record application and install, single threaded, with
the events of the journal at the steps it names.
"""
from __future__ import annotations

import hashlib
import json
import threading
from typing import Any, Mapping, Sequence

DOMAIN = b"mesh.spot.chain.v1\x00"
MAX_EVENTS = 1024
MAX_RUNS = 256
MAX_STEPS = 4096
MAX_EXPERT_ROWS = 4096
_HEX = frozenset("0123456789abcdef")


class ChainError(ValueError):
    """A segment that is not well formed."""


class ChainInconsistent(Exception):
    """What the learner signed contradicts itself or the records (the message is the verdict's reason)."""


class Defer(Exception):
    """The replay cannot reach this unit yet (an earlier offer of the chain has not been seen)."""


def _hex(x: Any, n: int | None, what: str, *, lo: int = 1, hi: int = 64) -> str:
    if not isinstance(x, str) or not set(x) <= _HEX or (n is not None and len(x) != n) or not (lo <= len(x) <= hi):
        raise ChainError(what)
    return x


def _int(x: Any, what: str, hi: int = 2 ** 53) -> int:
    if type(x) is not int or not (0 <= x <= hi):
        raise ChainError(what)
    return x


def validate(doc: Any) -> dict:
    """The segment as a plain dict of ints, strings and lists (what `Span.chain` holds); raises ChainError."""
    if not isinstance(doc, dict) or not set(doc) <= {"a", "p", "h", "g", "i", "b", "l", "x", "y", "k", "v", "e"} or not {"a", "p", "h", "g", "b", "l"} <= set(doc):
        raise ChainError("fields")
    a, p = _int(doc["a"], "anchor"), _int(doc["p"], "from")
    if a < 1 or p < a - 1:
        raise ChainError("from_before_the_anchor")
    out: dict[str, Any] = {"a": a, "p": p, "h": _hex(doc["h"], 32, "digest"), "g": _hex(doc["g"], 32, "digest")}
    for key, width in (("i", 3), ("b", 3), ("k", 6)):
        rows = doc.get(key, [])
        if not isinstance(rows, list) or len(rows) > MAX_EVENTS:
            raise ChainError(key)
        got = []
        for row in rows:
            if not isinstance(row, list) or (len(row) != width and not (key == "i" and len(row) == 4 and row[3] in (1, 2) and type(row[3]) is int)
                                             and not (key == "k" and len(row) == 7)):
                raise ChainError(key)
            if key == "i":
                got.append([_int(row[0], "step"), _int(row[1], "fragment", 1 << 20), _int(row[2], "version")] + ([int(row[3])] if len(row) == 4 else []))
            elif key == "b":
                got.append([_int(row[0], "step"), _int(row[1], "fragment", 1 << 20), _hex(row[2], None, "offer_id")])
            else:
                got.append([_int(row[0], "step"), _int(row[1], "layer", 1 << 20), _int(row[2], "expert", 1 << 20), _int(row[3], "base"),
                            _int(row[4], "scale"), _hex(row[5], 16, "checksum")] + ([_int(row[6], "capture_step")] if len(row) == 7 else []))
        if got != sorted(got):
            raise ChainError(f"{key}_not_sorted")
        if key in doc:
            out[key] = got
    if "e" in doc:
        es = doc["e"]
        if not isinstance(es, list) or not (1 <= len(es) <= MAX_EXPERT_ROWS):
            raise ChainError("e")
        rows_e = [[_int(r[0], "step"), _int(r[1], "layer", 1 << 20), _int(r[2], "expert", 1 << 20)] if isinstance(r, list) and len(r) == 3 else _hex(None, 1, "e") for r in es]
        if rows_e != sorted(rows_e):
            raise ChainError("e_not_sorted")
        out["e"] = rows_e
    if "v" in doc:
        vs = doc["v"]
        if not isinstance(vs, list) or not (1 <= len(vs) <= MAX_EXPERT_ROWS):
            raise ChainError("v")
        rows_v = []
        for row in vs:
            if not isinstance(row, list) or len(row) != 5:
                raise ChainError("v")
            rows_v.append([_int(row[0], "layer", 1 << 20), _int(row[1], "expert", 1 << 20), _int(row[2], "base"), _int(row[3], "scale"), _hex(row[4], 16, "checksum")])
        if rows_v != sorted(rows_v):
            raise ChainError("v_not_sorted")
        out["v"] = rows_v
    runs = doc["l"]
    if not isinstance(runs, list) or not (1 <= len(runs) <= MAX_RUNS):
        raise ChainError("rates")
    out["l"] = [[_hex(r[0], 16, "rate"), _int(r[1], "rate_steps", MAX_STEPS)] if isinstance(r, list) and len(r) == 2 else _hex(None, 1, "rate") for r in runs]
    if any(r[1] < 1 for r in out["l"]):
        raise ChainError("rate_steps")
    if ("x" in doc) != ("y" in doc):
        raise ChainError("extra")
    if "x" in doc:
        xs = doc["x"]
        if not isinstance(xs, list) or not (1 <= len(xs) <= 64):
            raise ChainError("extra")
        ents = []
        for row in xs:
            if not isinstance(row, list) or len(row) != 6:
                raise ChainError("extra_entry")
            ents.append([_hex(row[0], None, "range_id"), _int(row[1], "part", 1 << 20), _int(row[2], "off", 1 << 40), _int(row[3], "end_part", 1 << 20),
                         _int(row[4], "end_off", 1 << 40), _int(row[5], "batches", MAX_STEPS)])
        out["x"], out["y"] = ents, _hex(doc["y"], 32, "extra_digest")
    return out


def anchor_digest(run_id: str, node_id: int, incarnation: int, first_step: int, marker: Sequence[int], expert_rows: Sequence = ()) -> str:
    h = hashlib.sha256(DOMAIN + f"{run_id}|{int(node_id)}|{int(incarnation)}|{int(first_step)}|".encode("utf-8"))
    h.update(",".join(str(int(x)) for x in marker).encode("utf-8"))
    for row in expert_rows:           # the expert versions held at the reset (none: a learner at the genesis versions)
        h.update(("|" + ",".join(str(x) for x in row)).encode("utf-8"))
    return h.hexdigest()[:32]


def next_digest(prev: str, step: int, installs: Sequence, experts: Sequence, batch_hex: str, rate_bits: str, captures: Sequence,
                evidence: Sequence = ()) -> str:
    line = json.dumps([int(step), [[int(f), int(v), int(b)] for f, v, b in installs], [[int(x) if not isinstance(x, str) else x for x in row] for row in experts],
                       str(batch_hex), str(rate_bits), [[int(f), str(o)] for f, o in captures]]
                      + ([[[int(a), int(b)] for a, b in evidence]] if evidence else []), separators=(",", ":"))
    return hashlib.sha256(bytes.fromhex(prev) + line.encode("utf-8")).hexdigest()[:32]


# ====================================================================================================
# the learner side
# ====================================================================================================

class Journal:
    """The journal of one chain of one learner (from a reset on). Trainer thread writes steps, installs and
    captures; the poll thread notes acceptances; the offer worker reads segments."""

    def __init__(self, run_id: str, node_id: int, incarnation: int) -> None:
        self.run_id, self.node_id, self.incarnation = str(run_id), int(node_id), int(incarnation)
        self._cv = threading.Condition()
        self.A: int | None = None
        self.broken: str | None = "no_anchor_yet"
        self.stats = {"chains": 0, "breaks": {}, "segments": 0, "segments_refused": {}, "longest_steps": 0, "steps_chained": 0}
        self._reset()

    def _reset(self) -> None:
        self.d: dict[int, str] = {}
        self.rate: dict[int, str] = {}
        self.bd: dict[int, str] = {}
        self.installs: list[tuple[int, int, int, int]] = []
        self.experts: list[tuple] = []
        self.anchor_rows: list = []
        self.evidence: list[tuple[int, int, int]] = []
        self.captures: list[tuple[int, int, str]] = []
        self.boundary: dict[str, int] = {}
        self.accepted: list[int] = []
        self.closed = 0

    # ---- trainer thread ---------------------------------------------------------------------------
    def start(self, first_step: int, marker: Sequence[int], expert_rows: Sequence = ()) -> None:
        with self._cv:
            self._reset()
            self.A = int(first_step)
            self.broken = None
            self.closed = self.A - 1
            self.anchor_rows = sorted([int(r[0]), int(r[1]), int(r[2]), int(r[3]), str(r[4])[:16]] for r in expert_rows)
            self.d[self.A - 1] = anchor_digest(self.run_id, self.node_id, self.incarnation, self.A, marker, self.anchor_rows)
            self.stats["chains"] += 1

    def brk(self, reason: str) -> None:
        with self._cv:
            if self.broken is None:
                self.broken = str(reason)
                r = self.stats["breaks"]
                r[str(reason)] = r.get(str(reason), 0) + 1
                if self.A is not None:
                    self.stats["longest_steps"] = max(self.stats["longest_steps"], self.closed - self.A + 1)
            self._cv.notify_all()

    def note_install(self, after_step: int, fragment_id: int, version: int, banked: int = 0) -> None:
        with self._cv:
            if self.broken is None:
                self.installs.append((int(after_step), int(fragment_id), int(version), int(banked)))

    def note_expert(self, after_step: int, layer: int, expert: int, base: int, scale: int, checksum: str, capture_step: int | None = None) -> None:
        with self._cv:
            if self.broken is None:
                row = (int(after_step), int(layer), int(expert), int(base), int(scale), str(checksum)[:16])
                self.experts.append(row + ((int(capture_step),) if capture_step is not None else ()))

    def note_evidence(self, step: int, layer: int, expert: int) -> None:
        """Evidence of (layer, expert) was captured after `step`, before the next step (trainer thread)."""
        with self._cv:
            if self.broken is None:
                self.evidence.append((int(step), int(layer), int(expert)))

    def note_capture(self, step: int, fragment_id: int, offer_id: str) -> None:
        with self._cv:
            if self.broken is None:
                self.captures.append((int(step), int(fragment_id), str(offer_id)))
                self.boundary[str(offer_id)] = int(step)

    def close_step(self, step: int, rate_bits: str | None, batch_hex: str | None) -> None:
        """After the captures of `step`: its rate, its batches; the journal line of the step is final."""
        why = None
        with self._cv:
            if self.broken is None:
                t = int(step)
                if t != self.closed + 1:
                    why = "step_missed"
                elif rate_bits is None or batch_hex is None:
                    why = "rate_or_batches_unknown"
                elif t - int(self.A) >= MAX_STEPS - 1:
                    why = "chain_too_long"
                else:
                    self.rate[t], self.bd[t] = str(rate_bits), str(batch_hex)
                    self.d[t] = next_digest(self.d[t - 1], t, [(f, v, b) for s, f, v, b in sorted(self.installs) if s == t - 1],
                                            [tuple(row[1:]) for row in sorted(self.experts) if row[0] == t - 1],
                                            self.bd[t], self.rate[t], [(f, o) for s, f, o in sorted(self.captures) if s == t],
                                            [(a, b) for s, a, b in sorted(self.evidence) if s == t - 1])
                    self.closed = t
                    self.stats["steps_chained"] += 1
            self._cv.notify_all()
        if why is not None:
            self.brk(why)

    # ---- poll thread ------------------------------------------------------------------------------
    def note_accepted(self, offer_id: str) -> None:
        with self._cv:
            t = self.boundary.get(str(offer_id))
            if t is not None and self.broken is None:
                self.accepted.append(int(t))

    # ---- offer worker -----------------------------------------------------------------------------
    def segment(self, boundary_step: int, span_start: int, span_log: Any, *, wait_s: float = 10.0) -> dict | None:
        """The segment an offer captured at `boundary_step` signs, or None (the chain is broken, or the
        segment cannot be said within the bounds: the caller withholds the offer)."""
        t = int(boundary_step)
        with self._cv:
            if self.broken is None and self.closed < t:
                self._cv.wait_for(lambda: self.closed >= t or self.broken is not None, timeout=float(wait_s))
            if self.broken is not None or self.A is None or self.closed < t or t < self.A:
                return self._refused("broken" if self.broken is not None else "step_not_closed")
            A = int(self.A)
            p = max([A - 1] + [b for b in self.accepted if b < t])
            runs: list[list] = []
            for s in range(p + 1, t + 1):
                bits = self.rate[s]
                if runs and runs[-1][0] == bits:
                    runs[-1][1] += 1
                else:
                    runs.append([bits, 1])
            doc: dict[str, Any] = {"a": A, "p": p, "h": self.d[p], "g": self.d[t],
                                   "b": sorted([s, f, o] for s, f, o in self.captures if p < s <= t), "l": runs}
            ins = sorted(([s, f, v, int(b)] if b else [s, f, v]) for s, f, v, b in self.installs if p <= s < t)
            if ins:
                doc["i"] = ins
            exp = sorted(list(row) for row in self.experts if p <= row[0] < t)
            if exp:
                doc["k"] = exp
            ev = sorted([s, a, b] for s, a, b in self.evidence if p <= s < t)
            if ev:
                doc["e"] = ev
            if (p == A - 1 or int(span_start) == A) and self.anchor_rows:
                # (every offer whose span starts at the anchor: an audit offer of a later fragment is replayed from the
                #  reset too, possibly by a validator process that never saw the first offer; run c2)
                doc["v"] = [list(r) for r in self.anchor_rows]
        if len(doc["b"]) > MAX_EVENTS or len(doc.get("i", ())) > MAX_EVENTS or len(doc.get("k", ())) > MAX_EVENTS or len(runs) > MAX_RUNS \
                or len(doc.get("v", ())) > MAX_EXPERT_ROWS or len(doc.get("e", ())) > MAX_EXPERT_ROWS:
            return self._refused("too_many_events")
        if p + 1 < int(span_start):
            extra = span_log.span(int(span_start) - 1 - p, end_step=int(span_start) - 1) if span_log is not None else None
            if extra is None:
                return self._refused("batches_before_the_span_not_held")
            doc["x"], doc["y"] = [e.as_list() for e in extra.entries], extra.digest
        with self._cv:
            self.stats["segments"] += 1
        return doc

    def _refused(self, why: str) -> None:
        with self._cv:
            r = self.stats["segments_refused"]
            r[why] = r.get(why, 0) + 1
        return None


# ====================================================================================================
# the validator side
# ====================================================================================================

class ChainReplay:
    """One continuation: the replay of one learner from one anchor, step by step, on a `spot_stack.RunStack`.

    source     `pub(f, v)`, `blocks_of(range id)`, `record(f, v)` -> (record, blob | None)
    limit      steps the validator follows after the anchor's first step (its private choice)
    """

    def __init__(self, stack: Any, source: Any, *, run_id: str, node_id: int, incarnation: int, first_step: int, marker: Sequence[int],
                 versions: Sequence[int], max_lr: float, limit_steps: int, expert_source: Any = None, expert_rows: Sequence = ()) -> None:
        self.stack, self.source = stack, source
        self.run_id, self.node, self.inc, self.A = str(run_id), int(node_id), int(incarnation), int(first_step)
        self.marker = tuple(int(x) for x in marker)
        self.versions = [int(v) for v in versions]
        self.max_lr = float(max_lr)
        self.limit = int(first_step) - 1 + max(1, int(limit_steps))
        self.expert_source = expert_source
        self.expert_rows = sorted([int(r[0]), int(r[1]), int(r[2]), int(r[3]), str(r[4])] for r in expert_rows)
        self.d: dict[int, str] = {self.A - 1: anchor_digest(run_id, node_id, incarnation, first_step, marker, self.expert_rows)}
        self.steps: dict[int, dict] = {}            # step -> {"rate", "batches", "bd", "installs" (after step-1), "experts", "captures"}
        self.logged = self.A - 1                    # the journal is known through this step
        self.pos = self.A - 1                       # the replay has made every step through this one
        self.waiting: dict[str, tuple] = {}         # offer id -> (env, span) whose segment starts beyond `logged`
        self.seen: set[str] = set()
        self.built: dict[tuple[int, str], tuple] = {}
        self.ended: str | None = None
        self.bad: dict[str, str] = {}               # offer id -> the reason its own segment is inconsistent
        self.stats = {"steps": 0, "installs": 0, "captures": 0, "segments": 0, "expert_installs": 0, "judged": 0}
        self._started = False

    # ---- the journal, merged from the learner's accepted offers ---------------------------------------
    def feed(self, env: Any, span: Any) -> None:
        oid = str(env.offer_id)
        if oid in self.seen or span is None or span.chain is None or int(span.chain["a"]) != self.A or int(env.node_id) != self.node:
            return
        self.seen.add(oid)
        self.waiting[oid] = (env, span)
        self._merge()

    def _merge(self) -> None:
        from mesh.guards import spot_span as SP

        progress, failed = True, set()
        while progress:
            progress = False
            for oid in sorted(self.waiting, key=lambda o: int(self.waiting[o][1].chain["p"])):
                env, span = self.waiting[oid]
                if int(span.chain["p"]) > self.logged or oid in failed:
                    continue
                try:
                    self._take(env, span)
                except ChainInconsistent as exc:
                    self.bad[oid] = str(exc)
                except SP.SpanError as exc:          # the tokens are not the ones the segment names
                    self.bad[oid] = str(exc)
                except Exception as exc:  # noqa: BLE001 - what this validator could not read now (a grant's tokens): tried again at the next look
                    failed.add(oid)
                    self.stats["segment_read_errors"] = int(self.stats.get("segment_read_errors", 0)) + 1
                    self.stats_last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                    continue
                del self.waiting[oid]
                progress = True
                break

    def _take(self, env: Any, span: Any) -> None:
        import math

        from mesh.guards import spot_span as SP
        from mesh.guards.spot_stack import rate_of

        c = span.chain
        p, T = int(c["p"]), int(span.start_step) + int(span.steps) - 1
        if T <= p or p < self.A - 1:
            raise ChainInconsistent("continuation_segment_range")
        if self.d.get(p) != c["h"]:
            raise ChainInconsistent("continuation_journal_inconsistent")
        if T - self.A >= MAX_STEPS:
            raise ChainInconsistent("continuation_too_long")
        rates = [bits for bits, n in c["l"] for _ in range(int(n))]
        if len(rates) != T - p:
            raise ChainInconsistent("continuation_rates_do_not_cover_the_steps")
        for bits in rates:
            r = rate_of(bits)
            if not math.isfinite(r) or r <= 0.0 or r > self.max_lr:
                raise ChainInconsistent("audit_rate_above_sealed_peak")
        acc = int(self.stack.accumulation)
        # the batches of steps p+1 .. T: the extra entries, then the offer's own span
        own = SP.pack_span(span, self.source.blocks_of)
        if len(own) != int(span.steps) * acc:
            raise ChainInconsistent("span_batches_per_step_differ")
        by_step: dict[int, list] = {int(span.start_step) + i: list(own[i * acc:(i + 1) * acc]) for i in range(int(span.steps))}
        if "x" in c:
            n_extra = int(span.start_step) - 1 - p
            if n_extra < 1:
                raise ChainInconsistent("continuation_extra_batches_not_needed")
            ents = tuple(SP.Entry(*row) for row in c["x"])
            extra = SP.pack_span(SP.Span(start_step=p + 1, steps=n_extra, rows=span.rows, seq=span.seq, digest=c["y"], entries=ents), self.source.blocks_of)
            if len(extra) != n_extra * acc:
                raise ChainInconsistent("span_batches_per_step_differ")
            for i in range(n_extra):
                by_step[p + 1 + i] = list(extra[i * acc:(i + 1) * acc])
        elif p + 1 < int(span.start_step):
            raise ChainInconsistent("continuation_steps_without_batches")
        installs: dict[int, list] = {}
        for row in c.get("i", ()):
            s, f, v = row[0], row[1], row[2]
            if not (p <= s < T):
                raise ChainInconsistent("continuation_event_outside_the_segment")
            installs.setdefault(int(s) + 1, []).append((int(f), int(v), int(row[3]) if len(row) == 4 else 0))
        experts: dict[int, list] = {}
        for row in c.get("k", ()):
            s = row[0]
            if not (p <= s < T):
                raise ChainInconsistent("continuation_event_outside_the_segment")
            experts.setdefault(int(s) + 1, []).append(tuple(row[1:]))
        captures: dict[int, list] = {}
        for s, f, o in c["b"]:
            if not (p < s <= T):
                raise ChainInconsistent("continuation_event_outside_the_segment")
            captures.setdefault(int(s), []).append((int(f), str(o)))
        evidence: dict[int, list] = {}
        for s, a, b in c.get("e", ()):
            if not (p <= s < T):
                raise ChainInconsistent("continuation_event_outside_the_segment")
            evidence.setdefault(int(s) + 1, []).append((int(a), int(b)))
        if (int(env.fragment_id), str(env.offer_id)) not in captures.get(T, ()):
            raise ChainInconsistent("continuation_offer_not_in_its_own_journal")
        d = c["h"]
        new: dict[int, dict] = {}
        for i, t in enumerate(range(p + 1, T + 1)):
            bd = hashlib.sha256(b"".join(b.digest() for b in by_step[t])).hexdigest()[:32]
            d = next_digest(d, t, installs.get(t, ()), experts.get(t, ()), bd, rates[i], captures.get(t, ()), evidence.get(t, ()))
            if t <= self.logged:
                if self.d[t] != d:
                    raise ChainInconsistent("continuation_journal_inconsistent")
            else:
                new[t] = {"rate": rate_of(rates[i]), "batches": by_step[t], "installs": installs.get(t, []), "experts": experts.get(t, []),
                          "captures": captures.get(t, []), "evidence": evidence.get(t, []), "d": d}
        if d != c["g"]:
            raise ChainInconsistent("continuation_journal_inconsistent")
        for t in sorted(new):
            self.steps[t] = new[t]
            self.d[t] = new[t]["d"]
            self.logged = t
        self.stats["segments"] += 1

    # ---- the replay -----------------------------------------------------------------------------------
    def _start(self) -> None:
        import torch

        st, src = self.stack, self.source
        learner = st.learner
        pubs = [src.pub(g, self.versions[g]) for g in range(len(st.layouts))]
        st.reset_to(pubs)
        if self.expert_source is not None:
            self.expert_source.reset(st, self.expert_rows)      # the bank at the versions the learner held; the defined reset state
        elif self.expert_rows:
            from mesh.guards.spot_native import SourceUnavailable
            raise SourceUnavailable("expert_versions_not_followed")
        learner.node_id = self.node
        learner._step = self.A - 1
        with torch.no_grad():
            for g, slot in enumerate(learner._slots):
                with slot.lock:
                    if slot.pending is not None:
                        learner._settle_pending(slot, slot.pending)
                    slot.job = None
                    slot.ready = None
                    flat = pubs[g].to(slot.pub.dtype)
                    slot.pub = flat
                    slot.version = int(self.versions[g])
                    slot.digest = str(slot.layout.digest(flat))
                    slot.c_steps = slot.c_tokens = 0
                    slot.carried_steps = slot.carried_tokens = 0
                    slot.captured_steps = slot.captured_tokens = 0
                    slot.window_base = None
                    slot.anchored = True
                    slot.rewarm_until = None
                    slot.hydrating = slot.needs_hydrate = False
                    slot.debt_age_by_class.clear()
                    slot.leak_streak_by_class.clear()
                    slot.order_queued = False
                    if slot.layout.router:
                        slot.router_captures = {}
                        slot.router_capture_versions = {}
                        slot.router_anchor = None
                        slot.router_anchor_consumed = None
                        slot.router_last_capture_step = self.A - 1
                        slot.router_installed = flat.detach().to(dtype=torch.float32, device="cpu").clone()
                    else:
                        slot.e.zero_()
                    if int(self.versions[g]) >= 1:
                        rec, _blob = src.record(g, int(self.versions[g]))
                        slot.density_policy = None
                        slot.cov_version = -1
                        learner._note_record_stats(slot, rec)
                        slot.term = max(int(slot.term), int(getattr(rec, "term", slot.term)))
        with learner._work_lock:
            learner._job_order.clear()
        # WHEN a window is captured is the learner's signed event (journal `b`), not this replay's decision: the
        # guards of a capture that read what the replay does not hold (the coverage rotation's salt from a record
        # of before the anchor, a join ramp, a hold) are off here; the home judges turns on its own side
        import dataclasses
        if getattr(learner.cfg, "coverage_spread", False):
            learner.cfg = dataclasses.replace(learner.cfg, coverage_spread=False)
        learner._contribution_scale = None
        learner._offer_hold = None
        self._hook(learner)
        self._started = True

    def _hook(self, learner: Any) -> None:
        """The send lane of the replay's learner: every offer is handed over, acknowledged at once, kept."""
        from mesh.runtime.trunk_syncer.learner import _SendHandle

        chain = self

        def dispatch(slot, pend, env, packets, nbytes):  # noqa: ANN001
            chain._last_built = (env, dict(packets))
            handle = _SendHandle(dispatched_at=0.0)
            # (`refused`: the learner's offer was still on its way when its window was banked: built, scaled at the
            #  dispatch, never debited)
            handle.outcome, handle.settled = ("refused" if getattr(chain, "_dispatch_refused", False) else "accepted"), True
            handle.done.set()
            return handle

        learner._dispatch_send = dispatch
        learner._check_head = lambda slot: None
        learner._send_lane_has_room = lambda: True

    def advance(self, to_step: int) -> None:
        """Replay through `to_step` (never beyond the journal known, never beyond the private limit)."""
        from mesh.guards.spot_native import SourceUnavailable
        from mesh.guards.spot_validator import CouldNotReplay

        if self.ended:
            return
        if not self._started:
            try:
                self._start()
            except SourceUnavailable as exc:
                self.ended = f"could_not_start:{exc}"
                raise CouldNotReplay(str(exc)) from None
        target = min(int(to_step), self.logged, self.limit)
        while self.pos < target:
            t = self.pos + 1
            try:
                self._one(t)
            except SourceUnavailable as exc:
                self.ended = f"source:{exc}"
                raise CouldNotReplay(str(exc)) from None
            except ChainInconsistent as exc:
                self.ended = f"inconsistent:{exc}"
                raise
            except Exception as exc:  # noqa: BLE001
                from mesh.guards.spot_audit import AuditMismatch
                if isinstance(exc, AuditMismatch):          # e.g. an expert install the learner signed that cannot have been
                    self.ended = f"inconsistent:{exc}"
                    raise ChainInconsistent(str(exc)) from None
                raise
            self.pos = t
            self.stats["steps"] += 1

    def _one(self, t: int) -> None:
        import torch

        from mesh.runtime.trunk_syncer.learner import InstallReady

        st = self.stack
        learner = st.learner
        line = self.steps[t]
        for f, v, banked in sorted(line["installs"]):
            slot = learner._slots[int(f)]
            if int(slot.version) != int(v) - 1:
                raise ChainInconsistent("continuation_install_out_of_order")
            if banked:
                # the learner's window on the old version never reached its send lane (1), or was on its way when a
                # record that does not name it came (2: the dispatch's scale stands): the record banks it whole
                pend = slot.pending
                if slot.layout.router or pend is None or pend.encoded:
                    raise ChainInconsistent("continuation_banked_window_not_pending")
                if banked == 2:
                    self._encode(int(f), refused=True)
                    if pend.encoded:
                        raise ChainInconsistent("continuation_banked_window_not_pending")
                with slot.lock:
                    slot.job = None
            else:
                self._encode(int(f))                 # the offer left before its record: scale, debit, then the record's credit
            rec, blob = self.source.record(int(f), int(v))
            if blob is None and str(getattr(rec, "kind", "")) == "UPDATE" and getattr(rec, "blob_cid", "") and not bool(getattr(rec, "final", False)):
                from mesh.guards.spot_native import SourceUnavailable
                raise SourceUnavailable(f"update_blob_not_held:f{int(f)}")       # this validator's lack, nobody's fault
            ok = learner._apply_record(slot, rec, blob, expect_version=int(slot.version), expect_pub=slot.pub, expect_digest=str(slot.digest))
            ready = slot.ready
            if not ok or ready is None:
                # the replay's own learner refused a committed record that extends the version it holds (a term it
                # does not follow, a record of another epoch): this replay's limit, nobody's lie
                from mesh.guards.spot_native import SourceUnavailable
                raise SourceUnavailable(f"committed_record_not_applied_by_the_replay:f{int(f)}")
            if str(ready.kind) not in ("update", "noop"):
                raise ChainInconsistent("continuation_install_kind")
            done = learner.swap_installs([InstallReady(fragment_id=int(f), version=ready.version, digest=ready.digest, kind=ready.kind, ready_at=ready.ready_at)])
            if len(done) != 1:
                raise ChainInconsistent("continuation_install_not_applicable")
            self.stats["installs"] += 1
        if line["installs"]:
            st.adapter._after_trunk_overwrite()
        if line["experts"]:
            if self.expert_source is None:
                from mesh.guards.spot_validator import CouldNotReplay
                self.ended = "expert_versions_not_followed"
                raise CouldNotReplay("expert_versions_not_followed")
            self.expert_source.install(st, line["experts"], after_step=t - 1)
            self.stats["expert_installs"] += len(line["experts"])
        if line.get("evidence") and self.expert_source is not None and hasattr(self.expert_source, "capture"):
            # the heads the learner copied as evidence after step t-1. (A validator that follows no expert state does
            # not copy them: a capture changes nothing the step reads; the install that would need the copy cannot be
            # replayed by it anyway and is answered `expert_versions_not_followed` above.)
            self.expert_source.capture(st, list(line["evidence"]), step=t - 1)
        st.train_step(list(line["batches"]), t - 1, lr=float(line["rate"]))
        tokens = int(st.recipe.rows) * int(st.recipe.seq)
        learner._step = t
        learner._nominal_tokens_per_step = tokens
        for slot in learner._slots:
            with slot.lock:
                slot.c_steps += 1
                slot.c_tokens += tokens
        for f, oid in sorted(line["captures"]):
            slot = learner._slots[int(f)]
            before = slot.pending
            learner._maybe_offer(slot, t)
            pend = slot.pending
            if pend is None or pend is before:
                raise ChainInconsistent("continuation_capture_not_possible")
            old = pend.offer_id
            pend.offer_id = str(oid)
            if slot.layout.router and old in slot.router_captures:
                slot.router_captures[str(oid)] = slot.router_captures.pop(old)
                slot.router_capture_versions[str(oid)] = slot.router_capture_versions.pop(old)
            self.stats["captures"] += 1
            if slot.layout.router:
                self._encode(int(f))
            # (a trunk fragment's offer is built when it is needed: at its record, or when its unit is judged;
            #  nothing else touches that fragment's residual in between, and a window the journal later says was
            #  banked unsent must not have been built at all)
        with learner._work_lock:
            learner._job_order.clear()

    def _encode(self, fragment_id: int, *, refused: bool = False) -> None:
        """Build, hand over and debit the pending offer of a fragment, if it has one that was not built yet.
        `refused`: hand it over and leave it undebited (journal install flag 2)."""
        import torch

        learner = self.stack.learner
        slot = learner._slots[int(fragment_id)]
        with slot.lock:
            job, pend = slot.job, slot.pending
            slot.job = None
            slot.order_queued = False
        if job is None or pend is None or job.pending is not pend or pend.encoded:
            return
        self._last_built = None
        self._dispatch_refused = bool(refused)
        try:
            with torch.no_grad():
                learner._encode_and_send(job)
        finally:
            self._dispatch_refused = False
        if self._last_built is None or (not slot.layout.router and not pend.encoded and not refused):
            raise ChainInconsistent("continuation_capture_not_encodable")
        self.built[(int(fragment_id), str(pend.offer_id))] = self._last_built
        while len(self.built) > 4096:
            self.built.pop(next(iter(self.built)))

    def offer_for(self, env: Any, span: Any) -> tuple:
        """(replayed envelope, packets) of the learner's offer `env`, replaying up to its boundary if needed.
        Raises Defer, ChainInconsistent, CouldNotReplay."""
        from mesh.guards.spot_validator import CouldNotReplay

        oid = str(env.offer_id)
        self.feed(env, span)
        if self.waiting:
            self._merge()                    # (segments whose tokens could not be read before)
        if oid in self.bad:
            raise ChainInconsistent(self.bad[oid])
        T = int(span.start_step) + int(span.steps) - 1
        if T > self.limit:
            raise CouldNotReplay("beyond_the_validators_private_continuation")
        if self.ended:
            raise CouldNotReplay(f"continuation_ended:{self.ended.split(':')[0]}")
        if oid in self.waiting or T > self.logged:
            raise Defer(oid)
        self.advance(T)
        got = self.built.get((int(env.fragment_id), oid))
        if got is None:
            pend = self.stack.learner._slots[int(env.fragment_id)].pending
            if pend is not None and str(pend.offer_id) == oid:
                self._encode(int(env.fragment_id))
                got = self.built.get((int(env.fragment_id), oid))
        if got is None:
            raise ChainInconsistent("continuation_offer_not_in_the_journal")
        self.stats["judged"] += 1
        return got


__all__ = ("Journal", "ChainReplay", "ChainError", "ChainInconsistent", "Defer", "validate", "anchor_digest", "next_digest")
