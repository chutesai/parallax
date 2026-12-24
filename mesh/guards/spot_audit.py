"""Audit windows: windows whose offer is a function of PUBLIC data, so a trusted replay is exact.

Why. A learner's offer depends on state no record holds (its optimizer moments, its residual, its adapters,
the other fragments mid-window). At the launch shape that state is 11 to 20 GB a learner (TRUST_SPOT.md):
nobody uploads it on demand. Instead, on a sealed cadence the learner does not HAVE private state.

TWO RULES LIVE HERE. Which one a run uses is decided by its sealed keys alone:

A. `spot_audit_every: N` WITHOUT `spot_data_span` (the measurement harness of the lane before): a completed
   grant is an AUDIT GRANT by a public hash of its id (`is_audit_grant`); a unit that cites one is judged
   exactly. Unchanged; nothing below touches it.

B. `spot_audit_every: N` WITH `spot_data_span` (the native learner; `mesh/guards/spot_window.py` is the
   learner side, `mesh/guards/spot_stack.py` the replay):

   SELECTION. The window a learner n starts on fragment f at base version v (after installing record v of f)
   is selected iff  first 8 bytes of SHA-256(domain | run id | n | f | v | beacon(f, v))  mod M == 0, where
   the beacon is the home's signature over the whole committed record (`spot_verdict.beacon_from_proof`; a
   record without that signature selects nobody). M = N x (trunk fragments that are not the router): every
   fragment has one window per H steps and ANY fragment's selection makes the whole learner audit, so a
   learner audits about one window in N in TIME.
   "Published after its commitment": record v of f is signed by the home only when it closes the round on
   base v-1, i.e. after every offer on base v-1 it merged was sent, the learner's own previous window on f
   included. The learner cannot compute the beacon of record v while it can still choose what to do in the
   window that ends in record v; and when it learns that the window on base v is selected, the windows it
   already sent are fixed. It CAN choose not to offer on base v at all: rule OWED.

   OWED. For admitted identity n (across ALL incarnations) and fragment f: let a = the base of n's last
   ACCEPTED offer on f (under any incarnation), or v-1 when n has none. If any u in (a, v] is selected for n
   (scan bounded by `SCAN` versions), n's offer on base v of f must carry a valid audit marker; an offer
   without one is a mismatch (`audit_window_not_performed`). Everybody who holds f's records and their proofs
   evaluates this. Because standing follows admitted identity n rather than incarnation, a checkpoint-free
   restart as a fresh incarnation cannot escape an owed audit window.

   THE MARKER, inside the span the learner signs (`spot_span.Span.audit`):
       a = [f, u, vmin, w0, w1, x]
       f, u    the fragment and record version whose selection the learner answers
       vmin    the lowest version it held of any fragment at the reset
       w0, w1  the versions held of fragments 0..11 and 12..23 as 4-bit (version - vmin), fragment i in bits
               4*(i mod 12) of its word (a spread above 15 cannot be signed: the window ends unmarked)
       x       the first 6 bytes of SHA-256 over the (layer, expert, base version, scale version) rows of
               the expert state held (decision B: the replay follows no expert state and refuses any
               vector but the genesis one: `could_not_replay: expert_versions_not_followed`)
   and beside it `Span.rates`: the learning rate applied at each step (see spot_span).
   A marker is VALID on an offer of fragment g at base v iff u is selected for the offer's node on f with
   the beacon of record u of f, u is at most the version of f the marker says was held, and the version of
   g the marker says was held is v.

   THE RESET (what a selected learner does, `spot_window`): every trunk fragment's live weights := the
   published version it holds (the router fragment too), every residual := 0, the trunk optimizer, the
   adapters, the adapter optimizer and the expert assignment counters := the state a freshly joined learner
   has (the genesis export restored), no install until the window's last step. Offers captured inside the
   window that cover exactly the steps since the reset carry the marker. `Envelope.state_root` of such an
   offer (when `spot_state_commitment` is sealed) is `reset_root(...)`: a function of public values only.

   JUDGEMENT (`judge_audit`, `thresholds_for`): a unit with a valid marker is judged EXACTLY against the
   replay from the reset state; a unit owed an audit without a marker, a marker that is not valid, a reset
   root that differs, a rate above the sealed peak and a span whose tokens are not the ones it names are
   mismatches by rule (the verdict's `audit` field says which, with the marker and the beacon used, so a
   third party recomputes the selection); every other unit is judged by the sealed tolerances.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from mesh.guards.spot_stats import SpotThresholds

DOMAIN = b"mesh.spot.audit.v1\x00"


def is_audit_grant(run_id: str, range_id: str, every: int) -> bool:
    """One grant in `every`, by a public hash of the run and the grant's id (0 or 1: never)."""
    n = int(every or 0)
    if n < 2 or not range_id:
        return False
    h = hashlib.sha256(DOMAIN + str(run_id).encode("utf-8") + b"\x00" + str(range_id).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % n == 0


def is_audit_unit(sealed: Mapping[str, Any], run_id: str, grant_ids: Sequence[str] | None) -> bool:
    ids = list(grant_ids or ())
    return len(ids) == 1 and is_audit_grant(run_id, str(ids[0]), int(sealed.get("spot_audit_every", 0) or 0))


def thresholds_for(sealed: Mapping[str, Any], run_id: str, grant_ids: Sequence[str] | None, audit: Mapping[str, Any] | None = None) -> SpotThresholds:
    """The sealed test of one unit. Rule B (the run seals the data span): exact for a unit whose audit
    status (`judge_audit`, carried in the verdict) is a valid marker or a mismatch by rule, the sealed
    tolerances otherwise. Rule A: exact for an offer that cites an audit grant. Used by the validator when
    it judges and by everybody who verifies its verdict."""
    if rule_b(sealed):
        if isinstance(audit, Mapping) and audit.get("status") in ("audit", "mismatch", "chain"):
            return SpotThresholds(exact=True)
        return SpotThresholds.from_sealed(sealed)
    if is_audit_unit(sealed, run_id, grant_ids):
        return SpotThresholds(exact=True)
    return SpotThresholds.from_sealed(sealed)


def audit_window_state(pub: Sequence[Any]) -> Any:
    """The reset state on the measurement harness: Pub of every fragment, a fresh private state (zero
    moments, genesis adapters), a zero residual."""
    from mesh.guards.spot_replay import WindowState

    return WindowState(pub=list(pub), private=None, e=None)


# ====================================================================================================
# rule B: selection by the record's beacon (sealed spot_data_span + spot_audit_every)
# ====================================================================================================

DOMAIN_SELECT = b"mesh.spot.audit.select.v1\x00"
DOMAIN_ROOT = b"mesh.spot.audit.reset.v1\x00"
DOMAIN_EXPERTS = b"mesh.spot.audit.experts.v1\x00"
SCAN = 4096                  # versions an owed audit is looked for below the offer's base
MARKER_LEN = 6
_WORD_FRAGMENTS = 12
MAX_FRAGMENTS = 2 * _WORD_FRAGMENTS
MAX_SPREAD = 15


class AuditMismatch(Exception):
    """A unit that is a mismatch by rule (the message is the verdict's reason); raised by a replay."""


def rule_b(sealed: Mapping[str, Any] | None) -> int:
    """N when the run seals the beacon rule (span and cadence), else 0."""
    if not isinstance(sealed, Mapping) or not sealed.get("spot_data_span"):
        return 0
    n = int(sealed.get("spot_audit_every", 0) or 0)
    return n if n >= 2 else 0


def modulus(every: int, judged_fragments: int) -> int:
    return max(2, int(every)) * max(1, int(judged_fragments))


def selected(run_id: str, node_id: int, fragment_id: int, version: int, beacon_hex: str | None, mod: int) -> bool:
    if not beacon_hex or int(mod) < 2 or int(version) < 1:
        return False
    try:
        beacon = bytes.fromhex(str(beacon_hex))
    except ValueError:
        return False
    h = hashlib.sha256(DOMAIN_SELECT + f"{run_id}|{int(node_id)}|{int(fragment_id)}|{int(version)}|".encode("utf-8") + beacon).digest()
    return int.from_bytes(h[:8], "big") % int(mod) == 0


def newest_owed(run_id: str, node_id: int, fragment_id: int, version: int, last_accepted_base: int | None, beacon_of: Any,
                mod: int, *, scan: int = SCAN) -> int | None:
    """The newest selected u in (a, version] (rule OWED), or None. `beacon_of(fragment, version)` gives the
    beacon hex of a record or None (unknown: that version selects nobody)."""
    v = int(version)
    low = (v - 1) if last_accepted_base is None else int(last_accepted_base)
    low = max(low, v - int(scan), 0)
    for u in range(v, low, -1):
        if selected(run_id, node_id, fragment_id, u, beacon_of(int(fragment_id), u), mod):
            return u
    return None


def expert_digest(rows: Sequence[Sequence[int]]) -> int:
    h = hashlib.sha256(DOMAIN_EXPERTS)
    for row in rows:
        for x in row:
            h.update(int(x).to_bytes(8, "big", signed=True))
    return int.from_bytes(h.digest()[:6], "big")


def pack_marker(fragment_id: int, version: int, versions: Sequence[int], experts: int) -> tuple[int, ...] | None:
    """The marker, or None when the versions held cannot be signed (more than 24 fragments, a spread over 15)."""
    vs = [int(x) for x in versions]
    if not vs or len(vs) > MAX_FRAGMENTS:
        return None
    vmin = min(vs)
    if max(vs) - vmin > MAX_SPREAD:
        return None
    words = [0, 0]
    for i, x in enumerate(vs):
        words[i // _WORD_FRAGMENTS] |= (x - vmin) << (4 * (i % _WORD_FRAGMENTS))
    return (int(fragment_id), int(version), vmin, words[0], words[1], int(experts))


def unpack_marker(marker: Sequence[int] | None, n_fragments: int) -> dict[str, Any] | None:
    if marker is None or len(marker) != MARKER_LEN or not (1 <= int(n_fragments) <= MAX_FRAGMENTS):
        return None
    f, u, vmin, w0, w1, x = (int(t) for t in marker)
    words = (w0, w1)
    versions = [vmin + ((words[i // _WORD_FRAGMENTS] >> (4 * (i % _WORD_FRAGMENTS))) & 15) for i in range(int(n_fragments))]
    if pack_marker(f, u, versions, x) != tuple(int(t) for t in marker) or not (0 <= f < int(n_fragments)):
        return None
    return {"fragment": f, "version": u, "versions": versions, "experts": x}


def reset_root(run_id: str, node_id: int, incarnation: int, start_step: int, versions: Sequence[int], digests: Sequence[str], experts: int) -> str:
    """The commitment of the reset state: 64 hex over what defines it. Public: the validator recomputes it
    from the marker, the span's first step and the digests of the published versions it holds."""
    h = hashlib.sha256(DOMAIN_ROOT + f"{run_id}|{int(node_id)}|{int(incarnation)}|{int(start_step)}|{int(experts)}|".encode("utf-8"))
    for v, d in zip(versions, digests):
        h.update(f"{int(v)}:{d}|".encode("utf-8"))
    return h.hexdigest()


def judge_audit(sealed: Mapping[str, Any] | None, run_id: str, env: Any, *, n_fragments: int, router_fragments: Sequence[int] = (),
                beacon_of: Any = None, last_accepted_base: Any = None) -> dict[str, Any]:
    """What a unit is under rule B, from its signed envelope and the records. Returns a dict of integers
    and strings (it goes into the verdict as `audit`):

        status   "off" (the run does not seal rule B) | "none" (an ordinary window) | "audit" (a valid
                 marker: judged exactly) | "mismatch" (`reason` says which rule) | "unknown" (`reason`: a
                 beacon the judge does not hold; nobody is struck)
        marker, marker_fragment, marker_version, beacon (the beacon the selection was computed with),
        modulus, owed (the version an unmarked offer owed an audit for)

    `beacon_of(fragment, version)` -> beacon hex | None; `last_accepted_base(fragment, below_version)` ->
    the base of the node's last accepted offer on the fragment in records below that version, or None."""
    from mesh.guards import spot_span as SP

    n = rule_b(sealed)
    out: dict[str, Any] = {"status": "off", "reason": ""}
    if not n:
        return out
    routers = {int(r) for r in router_fragments}
    mod = modulus(n, int(n_fragments) - len(routers))
    out.update(status="none", modulus=int(mod))
    fid, base, node = int(env.fragment_id), int(env.version), int(env.node_id)
    try:
        span = SP.span_of(env)
    except SP.SpanError:
        span = None
    beacon_of = beacon_of or (lambda _f, _v: None)
    marker = span.audit if span is not None else None
    if marker is not None:
        out["marker"] = [int(x) for x in marker]
        m = unpack_marker(marker, int(n_fragments))
        if m is None or m["fragment"] in routers or fid in routers:
            return dict(out, status="mismatch", reason="audit_marker_malformed")
        out.update(marker_fragment=int(m["fragment"]), marker_version=int(m["version"]))
        if int(m["versions"][fid]) != base:
            return dict(out, status="mismatch", reason="audit_marker_base_differs")
        self_anchor = bool(sealed.get("spot_continuation")) and int(m["version"]) == 0
        if not self_anchor and (not (1 <= m["version"] <= int(m["versions"][m["fragment"]])) or int(m["versions"][m["fragment"]]) - m["version"] > SCAN):
            return dict(out, status="mismatch", reason="audit_marker_version_not_held")
        if span.rates is None:
            return dict(out, status="mismatch", reason="audit_marker_without_rates")
        if self_anchor:
            # sealed spot_continuation: a learner may anchor itself (a reset nobody selected); it is judged
            # exactly like a selected one, and it does not answer an owed audit
            return dict(out, status="audit", self_anchor=1)
        beacon = beacon_of(m["fragment"], m["version"])
        if not beacon:
            return dict(out, status="unknown", reason="audit_beacon_unavailable")
        out["beacon"] = str(beacon)
        if not selected(run_id, node, m["fragment"], m["version"], beacon, mod):
            return dict(out, status="mismatch", reason="audit_marker_not_selected")
        return dict(out, status="audit")
    if fid in routers:
        return out
    last = last_accepted_base(fid, base) if last_accepted_base is not None else None
    owed = newest_owed(run_id, node, fid, base, last, beacon_of, mod)
    if owed is not None:
        return dict(out, status="mismatch", reason="audit_window_not_performed", owed=int(owed), beacon=str(beacon_of(fid, owed)),
                    marker_fragment=fid, marker_version=int(owed))
    if sealed.get("spot_continuation"):
        # every offer is anchored (above) or chained to an anchor by its signed journal (mesh/guards/spot_chain.py)
        if span is None or span.chain is None:
            return dict(out, status="mismatch", reason="offer_neither_anchored_nor_chained")
        return dict(out, status="chain", chain_anchor=int(span.chain["a"]), chain_boundary=int(span.start_step) + int(span.steps) - 1)
    return out


def verify_audit_claim(sealed: Mapping[str, Any] | None, run_id: str, node_id: int, audit: Mapping[str, Any] | None) -> bool:
    """A third party's check of a verdict's `audit` field from the verdict alone: the selection it states
    is what the hash gives for the beacon it states. (That the beacon is the record's is checked against
    the record proof by whoever holds it: `spot_check`.)"""
    if not isinstance(audit, Mapping) or audit.get("status") not in ("audit", "mismatch"):
        return True
    if audit.get("status") == "audit" and audit.get("self_anchor"):
        # sealed spot_continuation: a reset nobody selected claims no selection
        return bool(isinstance(sealed, Mapping) and sealed.get("spot_continuation")) and int(audit.get("marker_version", -1)) == 0
    reason = str(audit.get("reason") or "")
    if audit.get("status") == "mismatch" and reason not in ("audit_window_not_performed", "audit_marker_not_selected"):
        return True
    try:
        got = selected(run_id, int(node_id), int(audit["marker_fragment"]), int(audit["marker_version"]), str(audit["beacon"]), int(audit["modulus"]))
    except (KeyError, TypeError, ValueError):
        return False
    return got != (reason == "audit_marker_not_selected")
