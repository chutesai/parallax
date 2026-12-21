"""The independent checkers' own reading of the signed data span rule (sealed `update_guards.spot_data_span`).

A home refuses a trunk offer for its span (`mesh/guards/spot_span.py`, `SpanScope`, called inside the merge
after the grant citation check): no span, a span that is not canonical, more steps claimed than the span
holds, a grant the control store has no record of, a grant issued to another participant, a cursor outside
the grant's tokens, an extent no batch count explains, tokens the same author already had MERGED on that
fragment or that another offer of the same round names. Until this module both checkers saw those rows in
the signed records and could recompute none of them.

This is the rule written a second time, for the checkers, from what a checker is given and nothing else:

* the retained offer (its signed `data_span` text and its claimed steps),
* the earlier records of the fragment (which spans of that author were merged before: a span is spent when
  its record commits, so the consumption order is the commit order),
* the data authority's records of grants (`span_records`: to whom a grant was issued and the token count of
  each of its parts), as a collector reads them from the control store (`read_checker_span_records`).

It shares no code with `spot_span.py`; a test holds the two against each other on the same offers
(tests/guards/test_checker_spans.py). Both checkers call it through ONE function
(`independent_oracle.guard_note_row`), as they do for the grant refusals.

Decided BOTH ways (a home that refuses a span the rule takes, and a home that takes a span the rule
refuses, are divergences):

    guard_retry_data_span_missing      the retained offer carries no span
    guard_span_malformed               its text is not the canonical spelling of a span
    guard_span_steps_disagree          more steps claimed than the span holds, or fewer batches than steps
    guard_span_grant_owner_mismatch    a named grant's record names another participant
    guard_span_outside_grant           a cursor is not inside the grant's parts
    guard_span_extent_implausible      more tokens than the named batches can hold, or fewer than one a batch
    guard_span_overlap                 tokens of a span of the same author merged earlier on the fragment, of
                                       another entry of the same span, or of another offer of the same author
                                       in the same record that passed the span check

NOT decidable from records, and what is done (each such row is reported in `summary()` and, when it is a
refusal, stays under the checkers' existing limits on refusals accepted unverified):

    guard_retry_span_grant_record_absent    SHOWN when the collector's records do not hold the grant either.
        When they do hold it the row is left unverified, not called a divergence: a range id is a hash of
        the learner's own request, so a learner can name a grant BEFORE it is issued; the honest home finds
        no record, the collector later does.
    guard_retry_span_grant_interval_absent  SHOWN when the collector's record carries no part token counts;
        otherwise unverified (the record the home read is not the collector's).
    guard_retry_grant_unavailable           the control store was away at that moment: in no record. (The
        same name the grant citation check uses; it keeps the limit it already had.)
    any row whose span names a grant the collector's records do not hold (a grant that was outstanding when
        the home decided and was taken back without completing, or a record pruned since): the home had a
        record this checker cannot see. A refusal: unverified, limited. An ACCEPTED offer: counted in
        `accepted_spans_not_decided`.
    an overlap refusal of an author some of whose earlier merged spans on the fragment could not be
        resolved (same cause), or on a fragment whose chain the checker was not given from its first
        record: unverified, limited.

Two limits of the home that this rule does not copy, so a home at them reads as a divergence: the home
forgets extents beyond 262,144 (author, fragment, grant) keys, and a home that adopts a fragment from
another home's records does not learn the extents those records merged (`observe_replayed_record`).

No torch, no numpy. Nothing here is written anywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

SHOWN, ABSENT, UNKNOWN = "shown", "absent", ""        # the same three words `guard_refusal_cause` returns

MISSING = "guard_retry_data_span_missing"
MALFORMED = "guard_span_malformed"
STEPS = "guard_span_steps_disagree"
RECORD_ABSENT = "guard_retry_span_grant_record_absent"
INTERVAL_ABSENT = "guard_retry_span_grant_interval_absent"
OWNER = "guard_span_grant_owner_mismatch"
OUTSIDE = "guard_span_outside_grant"
IMPLAUSIBLE = "guard_span_extent_implausible"
OVERLAP = "guard_span_overlap"

DECIDED_BOTH_WAYS = (MISSING, MALFORMED, STEPS, OWNER, OUTSIDE, IMPLAUSIBLE, OVERLAP)
SHOWN_OR_LIMITED = (RECORD_ABSENT, INTERVAL_ABSENT)
SPAN_KINDS = frozenset(DECIDED_BOTH_WAYS + SHOWN_OR_LIMITED)
_SPAN_PREFIXES = ("guard_span_", "guard_retry_data_span_", "guard_retry_span_")

# Refusals a home decides AFTER the span check of the same merge pass (mesh/guards/engine.py,
# `prepare_class_merge`: the quarantine read, the norm screen, the duplicate and direction screens, the
# reference machine): such a row's span PASSED the home's check, exactly as an accepted row's did.
_AFTER_THE_SPAN_CHECK = ("guard_quarantined", "guard_norm_outlier", "guard_replay_dup", "guard_exact_dup", "guard_duplicate_replay",
                         "guard_near_dup_cluster", "guard_direction", "guard_zero_weight", "guard_loss_probe", "guard_layer")

_MAX_CHARS, _MAX_ENTRIES, _MAX_STEPS, _MAX_RATES = 6144, 64, 4096, 32
_HEXDIGITS = "0123456789abcdef"
_ACCEPTED = "accepted"
_KIND_UPDATE = "UPDATE"


def is_span_reason(reason: Any) -> bool:
    """Whether a recorded refusal's reason is one the span check writes."""
    r = str(reason)
    if r.startswith("rejected:"):
        r = r.split("rejected:", 1)[1]
    return r.startswith(_SPAN_PREFIXES)


def span_is_sealed(update_guards: Any) -> bool:
    return bool(isinstance(update_guards, Mapping) and update_guards.get("enabled") and update_guards.get("spot_data_span"))


def _kind(disposition: Any) -> str:
    d = str(disposition)
    if d.startswith("rejected:"):
        d = d.split("rejected:", 1)[1]
    return d.split(":", 1)[0]


# ----------------------------------------------------------------------------------------------------
# what a collector hands over
# ----------------------------------------------------------------------------------------------------

def checker_span_records(completed_records: Iterable[Mapping[str, Any]],
                         outstanding_ranges: Iterable[Mapping[str, Any]] = ()) -> dict[str, dict[str, Any]]:
    """range id -> {"participant_id", "part_tokens" (a list, or None when the record carries none), "source"}
    from the data authority's completed-grant records and its rows of grants still outstanding (a span may
    name a grant its learner is still training on). A completed record wins over an outstanding row."""
    out: dict[str, dict[str, Any]] = {}
    for source, rows in (("outstanding", outstanding_ranges), ("completed-grant", completed_records)):
        for rec in rows:
            interval = rec.get("visit_interval")
            parts = interval.get("part_tokens") if isinstance(interval, Mapping) else None
            out[str(rec["range_id"])] = {
                "participant_id": str(rec["participant_id"]),
                "part_tokens": [int(t) for t in parts] if isinstance(parts, (list, tuple)) and parts else None,
                "source": source,
            }
    return out


def read_checker_span_records(store: Any, run_id: str, *, revision: int = 0) -> dict[str, dict[str, Any]]:
    """The same, read from the run's control store at one revision (two range reads; nothing is written)."""
    from mesh.control import schema as _S
    from mesh.data import grants as _grants

    part = _S.Partition(str(run_id), "grants", "0")
    live: list[dict] = []
    rows, _rev = store.range_prefix(part.key("range/"), revision=int(revision))
    for row in rows:
        try:
            live.append(_grants.RANGE.decode(row.value))
        except Exception:  # noqa: BLE001 - a row that is no grant row names no grant
            continue
    return checker_span_records(_grants.read_completed_grant_records(store, str(run_id), revision=int(revision)), live)


def span_inputs_for_checkers(*, update_guards: Any, store: Any, run_id: str) -> dict[str, Any]:
    """The checkers' `span_records` argument for a run, as keyword arguments: {} when the run does not seal
    the span (the checkers then take none, as before)."""
    if not span_is_sealed(update_guards):
        return {}
    return {"span_records": read_checker_span_records(store, run_id)}


# ----------------------------------------------------------------------------------------------------
# the wire form, read again
# ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Run:
    range_id: str
    part: int
    off: int
    end_part: int
    end_off: int
    batches: int


@dataclass(frozen=True)
class _Read:
    steps: int
    rows: int
    seq: int
    runs: tuple[_Run, ...]

    @property
    def batches(self) -> int:
        return sum(r.batches for r in self.runs)


def _whole(x: Any, lo: int, hi: int) -> bool:
    return type(x) is int and lo <= x <= hi


def _is_hex(x: Any, lo: int, hi: int) -> bool:
    return isinstance(x, str) and lo <= len(x) <= hi and all(ch in _HEXDIGITS for ch in x)


def read_span(text: Any) -> _Read | None:
    """The span of a `data_span` text, or None when the text is not the canonical spelling of one (what a
    home refuses as `guard_span_malformed`). Written from the format's description in `spot_span.py`, not
    from its decoder."""
    if not isinstance(text, str) or not text or len(text) > _MAX_CHARS:
        return None
    try:
        doc = json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(doc, dict):
        return None
    need, may = {"v", "s", "n", "r", "q", "d", "e"}, {"a", "l"}
    if not need <= set(doc) or not set(doc) <= need | may:
        return None
    if type(doc["v"]) is not int or doc["v"] != 1:
        return None
    if not _is_hex(doc["d"], 32, 32):
        return None
    if not (_whole(doc["s"], 0, 2 ** 53) and _whole(doc["n"], 1, _MAX_STEPS) and _whole(doc["r"], 1, 1 << 16)
            and _whole(doc["q"], 1, 1 << 24)):
        return None
    raw = doc["e"]
    if not isinstance(raw, list) or not (1 <= len(raw) <= _MAX_ENTRIES):
        return None
    runs: list[_Run] = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 6 or not _is_hex(row[0], 1, 64):
            return None
        if not (_whole(row[1], 0, 1 << 20) and _whole(row[2], 0, 1 << 40) and _whole(row[3], 0, 1 << 20)
                and _whole(row[4], 0, 1 << 40) and _whole(row[5], 1, _MAX_STEPS)):
            return None
        if (row[3], row[4]) <= (row[1], row[2]):
            return None
        runs.append(_Run(row[0], row[1], row[2], row[3], row[4], row[5]))
    if "a" in doc:
        a = doc["a"]
        if not isinstance(a, list) or not (2 <= len(a) <= 8) or not _whole(a[0], 0, 1 << 20):
            return None
        if not all(_whole(x, 0, 2 ** 53) for x in a[1:]):
            return None
    if "l" in doc:
        rates = doc["l"]
        if "a" not in doc or not isinstance(rates, list) or not (1 <= len(rates) <= _MAX_RATES):
            return None
        total = 0
        for row in rates:
            if not isinstance(row, list) or len(row) != 2 or not _is_hex(row[0], 16, 16) or not _whole(row[1], 1, _MAX_STEPS):
                return None
            total += row[1]
        if total != doc["n"]:
            return None
    if json.dumps(doc, sort_keys=True, separators=(",", ":")) != text:
        return None
    return _Read(steps=doc["n"], rows=doc["r"], seq=doc["q"], runs=tuple(runs))


def _position(part_tokens: Sequence[int], part: int, off: int) -> int | None:
    """Tokens of the grant before a cursor (parts in order); None when the cursor is not in the grant. The
    cursor just past the last part is the grant's end."""
    count = len(part_tokens)
    if part == count:
        return sum(int(t) for t in part_tokens) if off == 0 else None
    if part < 0 or part > count or off < 0 or off > int(part_tokens[part]):
        return None
    return sum(int(t) for t in part_tokens[:part]) + off


def retained_span_text(offer: Mapping[str, Any] | None) -> str | None:
    """The `data_span` text of a retained offer: "" when the offer was retained and carries none, None when
    what was retained does not say (no envelope as sent and no `data_span` entry)."""
    if not isinstance(offer, Mapping):
        return None
    if "data_span" in offer:
        return str(offer["data_span"] or "")
    env = offer.get("envelope")
    if isinstance(env, Mapping):
        return str(env.get("data_span") or "")
    return None


def _retained_steps(offer: Mapping[str, Any], row: Any) -> int:
    env = offer.get("envelope")
    if isinstance(env, Mapping) and "c_steps" in env:
        return int(env["c_steps"] or 0)
    if "c_steps" in offer:
        return int(offer["c_steps"] or 0)
    return int(getattr(row, "c_steps", 0) or 0)


# ----------------------------------------------------------------------------------------------------
# the rule over a record chain
# ----------------------------------------------------------------------------------------------------

@dataclass
class SpanRow:
    """What the rule says of one contributor row, and how the record compares."""
    recorded: str = ""            # the recorded span refusal's kind; "" when the home's span check passed the offer
    expected: str = ""            # the kind the rule refuses the offer with; "" when it takes it (or cannot say)
    decided: bool = False         # whether `expected` is a decision (False: not decidable from what was given)
    why_not: str = ""             # when not decided: what is missing
    cause: str = UNKNOWN          # of a recorded refusal: SHOWN, ABSENT or UNKNOWN
    divergence: tuple[str, str, str, str] | None = None      # (kind, expected, actual, detail)


class IndependentSpanBook:
    """The span rule over the records of a run, fragment by fragment in version order."""

    def __init__(self, span_records: Mapping[str, Mapping[str, Any]] | None, participant_of_node: Mapping[int, str] | None,
                 *, grant_records: Mapping[str, Mapping[str, Any]] | None = None, router_fragments: Iterable[int] = ()) -> None:
        self.records_given = span_records is not None
        self.records: dict[str, dict[str, Any]] = {}
        # completed-grant records as the grant book has them name the participant and no parts: enough for
        # the owner, not for a cursor
        for rid, rec in (grant_records or {}).items():
            self.records[str(rid)] = {"participant_id": str(rec.get("participant_id", "")), "part_tokens": None}
        for rid, rec in (span_records or {}).items():
            parts = rec.get("part_tokens")
            self.records[str(rid)] = {"participant_id": str(rec.get("participant_id", "")),
                                      "part_tokens": [int(t) for t in parts] if parts else None}
        self.participant_of_node = {int(k): str(v) for k, v in (participant_of_node or {}).items()}
        self._router = {int(f) for f in router_fragments}
        self._merged: dict[tuple[str, int, str], list[tuple[int, int, str]]] = {}
        self._unresolved: set[tuple[str, int]] = set()        # (author, fragment) with a merged span this book could not resolve
        self._partial: set[int] = set()                       # fragments whose chain did not start at its first record
        self._seen: dict[int, int] = {}                       # fragment -> last version noted
        self._rows: dict[tuple[int, int, str], SpanRow] = {}
        self.counts: dict[str, int] = {}
        self.undecided: dict[str, dict[str, int]] = {}        # node -> {what: rows}

    def _inc(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def _author(self, node_id: int) -> str:
        return self.participant_of_node.get(int(node_id), "")

    # -- one offer by itself -----------------------------------------------------------------------
    def _alone(self, offer: Mapping[str, Any] | None, row: Any) -> tuple[str, Any]:
        """("refuse", kind) | ("extents", [(range id, first token, end token), ...]) | ("unknown", (hint, why))
        for one offer by what it says and the grant records, in the home's order of checks."""
        text = retained_span_text(offer)
        if text is None:
            return "unknown", ("", "the offer was not retained with its span")
        if text == "":
            return "refuse", MISSING
        span = read_span(text)
        if span is None:
            return "refuse", MALFORMED
        if _retained_steps(offer, row) > span.steps or span.batches < span.steps:      # type: ignore[arg-type]
            return "refuse", STEPS
        who = self._author(int(getattr(row, "node_id", 0)))
        out: list[tuple[str, int, int]] = []
        for run in span.runs:
            rec = self.records.get(run.range_id)
            if rec is None:
                return "unknown", (RECORD_ABSENT, "a named grant is in no record the collector read")
            if not who:
                return "unknown", ("", "the checker was not given the author's participant id")
            if rec["participant_id"] != who:
                return "refuse", OWNER
            parts = rec["part_tokens"]
            if not parts:
                return "unknown", (INTERVAL_ABSENT, "the collector's record of a named grant carries no part token counts")
            first, end = _position(parts, run.part, run.off), _position(parts, run.end_part, run.end_off)
            if first is None or end is None or end <= first:
                return "refuse", OUTSIDE
            if (end - first) > run.batches * span.rows * span.seq + len(parts) or (end - first) < run.batches:
                return "refuse", IMPLAUSIBLE
            out.append((run.range_id, first, end))
        return "extents", out

    @staticmethod
    def _cross(a: Sequence[tuple[str, int, int]], b: Sequence[tuple[str, int, int]]) -> bool:
        return any(x[0] == y[0] and x[1] < y[2] and y[1] < x[2] for x in a for y in b)

    @staticmethod
    def _within(ext: Sequence[tuple[str, int, int]]) -> bool:
        return any(ext[i][0] == ext[j][0] and ext[i][1] < ext[j][2] and ext[j][1] < ext[i][2]
                   for i in range(len(ext)) for j in range(i))

    def _merged_before(self, who: str, fid: int, oid: str, ext: Sequence[tuple[str, int, int]]) -> bool:
        for rid, first, end in ext:
            for got in self._merged.get((who, fid, rid), ()):
                if got[2] != oid and first < got[1] and got[0] < end:
                    return True
        return False

    # -- one record ------------------------------------------------------------------------------------
    def note_record(self, fragment_id: int, record: Any, retained: Mapping[str, Mapping[str, Any]]) -> None:
        """Judge every row of one record whose offer reached the home's span check, then spend the spans the
        record merged. A record is noted once; records of a fragment in version order."""
        fid, version = int(fragment_id), int(record.version)
        if fid in self._router:
            return
        last = self._seen.get(fid)
        if last is not None and version <= last:
            return
        if last is None and version != 1:
            self._partial.add(fid)
        self._seen[fid] = version

        reached: list[tuple[Any, str, str, str, Any]] = []      # row, offer id, recorded kind, what, value
        for row in record.contributors:
            d = str(row.disposition)
            kind = "" if d == _ACCEPTED else _kind(d)
            if d != _ACCEPTED and not (kind in SPAN_KINDS or kind.startswith(_SPAN_PREFIXES) or kind.startswith(_AFTER_THE_SPAN_CHECK)):
                continue        # refused before the span check: the span rule has nothing to say of it
            recorded = kind if (kind in SPAN_KINDS or kind.startswith(_SPAN_PREFIXES)) else ""
            oid = str(row.offer_id)
            what, value = self._alone(retained.get(oid), row)
            reached.append((row, oid, recorded, what, value))

        # offers of the record whose span passed the home's check, by author: two of them may not share tokens
        passed: dict[str, list[tuple[str, Any]]] = {}
        for row, oid, recorded, what, value in reached:
            if not recorded:
                passed.setdefault(self._author(int(row.node_id)) or f"node:{int(row.node_id)}", []).append(
                    (oid, value if what == "extents" else None))

        for row, oid, recorded, what, value in reached:
            nid = int(row.node_id)
            who = self._author(nid) or f"node:{nid}"
            got = SpanRow(recorded=recorded)
            self._rows[(fid, version, oid)] = got
            self._inc("rows_that_reached_the_span_check")
            siblings = [(o, e) for o, e in passed.get(who, ()) if o != oid]
            if what == "refuse":
                got.expected, got.decided = str(value), True
            elif what == "extents":
                blind = (fid in self._partial) or ((who, fid) in self._unresolved)
                if self._within(value) or self._merged_before(who, fid, oid, value) or any(
                        e is not None and self._cross(value, e) for _o, e in siblings):
                    got.expected, got.decided = OVERLAP, True
                elif blind or any(e is None for _o, e in siblings):
                    got.why_not = ("an earlier merged span of this author on the fragment could not be resolved" if blind
                                   else "another offer of this author in the record could not be resolved")
                else:
                    got.decided = True
            else:
                got.expected, got.why_not = str(value[0]), str(value[1])     # a hint, not a decision

            self._compare(got, fid, version, nid, accepted=(str(row.disposition) == _ACCEPTED))

        if str(getattr(record, "kind", "")) == _KIND_UPDATE:
            for row, oid, _recorded, what, value in reached:
                if str(row.disposition) != _ACCEPTED:
                    continue
                who = self._author(int(row.node_id)) or f"node:{int(row.node_id)}"
                if what == "extents":
                    for rid, first, end in value:
                        held = self._merged.setdefault((who, fid, rid), [])
                        if (first, end, oid) not in held:
                            held.append((first, end, oid))
                elif what == "unknown":
                    self._unresolved.add((who, fid))

    def _compare(self, got: SpanRow, fid: int, version: int, nid: int, *, accepted: bool) -> None:
        rec, exp = got.recorded, got.expected
        took = "accepted" if accepted else "passed by the span check"
        if got.decided:
            if rec == exp:
                if rec:
                    got.cause = SHOWN
                    self._inc("refusals_recomputed")
                else:
                    self._inc("passed_spans_recomputed")
                return
            if rec in SHOWN_OR_LIMITED:
                # the home read the control store at its own moment: a record the collector holds may not
                # have been there (a range id can be named before its grant is issued)
                self._undecided(nid, f"{rec}:the_collector_holds_the_record")
                return
            if not rec:
                got.divergence = ("guard_span_mismatch", f"refused: {exp}", took,
                                  "the span rule refuses this offer: its retained span, the grant records and the earlier records say so")
                self._inc("spans_taken_that_the_rule_refuses")
                return
            got.cause = ABSENT
            got.divergence = ("guard_refusal_cause_not_in_the_record",
                              (f"refused: {exp}" if exp else f"the cause of {rec} in the offer's span, the grant records and the earlier records"),
                              f"refused: {rec}" if exp else "absent: the rule takes this span",
                              "a refusal an honest home cannot have made of this offer")
            self._inc("refusals_whose_cause_is_absent")
            return
        # not decidable
        if rec and rec == exp and rec in SHOWN_OR_LIMITED:
            got.cause = SHOWN                       # the collector's records do not hold it either
            self._inc("refusals_recomputed")
            return
        self._undecided(nid, (rec or "accepted") + ":" + (got.why_not or "not decidable").replace(" ", "_"))
        if not rec:
            self._inc("accepted_spans_not_decided")

    def _undecided(self, nid: int, what: str) -> None:
        per = self.undecided.setdefault(str(int(nid)), {})
        per[what] = per.get(what, 0) + 1
        self._inc("rows_not_decided")

    def row(self, fragment_id: int, version: int, offer_id: str) -> SpanRow | None:
        return self._rows.get((int(fragment_id), int(version), str(offer_id)))

    def summary(self) -> dict[str, Any]:
        return {
            "span_records_given": bool(self.records_given),
            "grants_in_the_records": len(self.records),
            "decided_both_ways": list(DECIDED_BOTH_WAYS),
            "shown_or_left_under_the_limit": list(SHOWN_OR_LIMITED),
            "counts": dict(sorted(self.counts.items())),
            "not_decided_per_identity": {k: dict(sorted(v.items())) for k, v in sorted(self.undecided.items())},
            "fragments_not_given_from_their_first_record": sorted(self._partial),
        }


def span_book_for(update_guards: Any, span_records: Mapping[str, Mapping[str, Any]] | None,
                  grant_records: Mapping[str, Mapping[str, Any]] | None, grant_identities: Mapping[int, str] | None,
                  router_fragments: Iterable[int] = ()) -> IndependentSpanBook | None:
    """The book of a run that seals the span; None for every other run (the checkers then do what they did)."""
    if not span_is_sealed(update_guards):
        return None
    return IndependentSpanBook(span_records, grant_identities, grant_records=grant_records, router_fragments=router_fragments)


__all__ = ("IndependentSpanBook", "SpanRow", "SPAN_KINDS", "DECIDED_BOTH_WAYS", "SHOWN_OR_LIMITED", "SHOWN", "ABSENT", "UNKNOWN",
           "checker_span_records", "read_checker_span_records", "span_inputs_for_checkers", "span_book_for", "span_is_sealed",
           "is_span_reason", "read_span", "retained_span_text")
