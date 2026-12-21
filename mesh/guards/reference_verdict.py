"""A reference machine's strike or refusal as an independent checker verifies it: the CHECKER SIDE of the
signed reference verdict (design ruling 1 of design ruling, second half; format proposed to the spot
validation lane through the lane logs, 2026-12-18).

Today a reference machine's strike is a number the home writes into a record (`guard.ref.<node>`) and its
refusal a row's reason (`guard_loss_probe*`, `guard_layer*`): nobody can verify either, a home can invent
one for a learner that sent nothing, and both are reported under no limit. With a signed verdict per strike
and per refused row, named by the record, a checker verifies every one of them and none is taken on the
home's word.

THE VERDICT (v1) follows the conventions of the spot validation verdict: a canonical JSON object without a
float (sorted keys, separators "," and ":", ASCII), an Ed25519 signature over DOMAIN + the object without
`sig_hex`, by a key of the sealed `update_guards.spot_validator_pubkeys` (never a home key); its id is the
first 16 hex characters of the SHA-256 of the signed object. Fields, all required, no other:

    v = 1, kind = "reference_verdict", run_id, fragment_id, base_version, node_id, incarnation, offer_id,
    offer_cids ("<class>.<fresh|debt>" -> content id), reason (the strike's or the row's kind),
    strikes (>= 0: strikes of the reputation rule; 0 = a refusal without a strike),
    stats (name -> int: the machine's measured numbers, informative), decided_unix_ms, pubkey_hex, sig_hex

There is no sample tag and no probability: a reference machine judges every offer of its round.

HOW A RECORD NAMES IT: beside `guard.ref.<node>` = the total of strikes (unchanged: the ledger arithmetic
is what it was), the same record carries `guard.refv.<node>.<verdict id>` = the strikes of each verdict it
counts.

WHAT `check_reference_verdicts` REQUIRES, for a run where verdicts are required:
  1. the strikes a record names for a node (`guard.ref.<node>`) equal the sum over the verdicts it names;
  2. each named verdict was given and verifies under a sealed spot validator key that is not a home key;
  3. it is of that node, and carries the strikes the record gives it;
  4. THE UNIT IS BOUND TO A COMMITTED RECORD: a contributor row of that node with that offer id and
     incarnation, in a committed record of the verdict's fragment with a version above `base_version` and
     at most `base_version + 1 + max_version_lag`, stamped no later than the record that names the verdict;
  5. where the relays still hold the offer, its lanes' content ids are the verdict's `offer_cids`;
  6. a verdict is named once in the whole chain;
  7. a row REFUSED with a reference kind has a verdict of that kind for that offer among those given;
  8. with a ledger clock bound, the verdict's time is within it of the naming record's ledger time.
Anything else is a fault `guard_reference_*`. There is no "accepted unverified" outcome.

What a verdict does NOT prove: that the reference machine computed honestly (it is trusted for that, as a
home is trusted to merge; its key is separate from every home's, so one compromised home is not enough).

NOT HERE: the signer (the reference machine signing its verdicts) and the home naming the ids in its
records. Until they exist no run can seal `update_guards.reference_verdicts`: a run that did would have
every reference strike reported (fail closed).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

DOMAIN_REFERENCE = b"mesh.spot.reference.v1\x00"
KIND = "reference_verdict"
VID_HEX = 16
STAT_REF = "guard.ref."
STAT_REFV = "guard.refv."
REFERENCE_KIND_PREFIXES = ("guard_loss_probe", "guard_layer")
SEALED_SWITCH = "reference_verdicts"
_INT_FIELDS = ("v", "fragment_id", "base_version", "node_id", "incarnation", "strikes", "decided_unix_ms")
_STR_FIELDS = ("kind", "run_id", "offer_id", "reason", "pubkey_hex", "sig_hex")
_ALL_FIELDS = frozenset(_INT_FIELDS + _STR_FIELDS + ("offer_cids", "stats"))
MAX_STRIKES_PER_VERDICT = 64

Fault = tuple[int, int, str, str, str, int]      # (fragment, version, kind, expected, actual, node id)


class ReferenceVerdictError(ValueError):
    """A verdict that does not verify; `.reason` is one short token."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def canon(doc: Mapping[str, Any]) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def signing_bytes(body: Mapping[str, Any]) -> bytes:
    """What the reference machine signs: the domain, then the object without `sig_hex`."""
    return DOMAIN_REFERENCE + canon({k: v for k, v in body.items() if k != "sig_hex"})


def verdict_id(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canon(doc)).hexdigest()[:VID_HEX]


def _str_int_map(value: Any, *, values: type) -> bool:
    return isinstance(value, Mapping) and all(type(k) is str and type(v) is values for k, v in value.items())


def verify_reference_verdict(doc: Any, *, pubkeys: Sequence[str], home_pubkeys: Sequence[str] = (),
                             run_id: str | None = None) -> dict[str, Any]:
    """Verify one verdict against the sealed spot validator keys; returns it. Raises `ReferenceVerdictError`."""
    if not isinstance(doc, Mapping) or set(doc) != _ALL_FIELDS:
        raise ReferenceVerdictError("reference_verdict_malformed", "fields")
    for k in _INT_FIELDS:
        if type(doc[k]) is not int:
            raise ReferenceVerdictError("reference_verdict_malformed", k)
    for k in _STR_FIELDS:
        if type(doc[k]) is not str:
            raise ReferenceVerdictError("reference_verdict_malformed", k)
    if not _str_int_map(doc["offer_cids"], values=str) or not _str_int_map(doc["stats"], values=int):
        raise ReferenceVerdictError("reference_verdict_malformed", "offer_cids or stats")
    if (doc["v"] != 1 or doc["kind"] != KIND or not (0 <= doc["strikes"] <= MAX_STRIKES_PER_VERDICT)
            or not doc["reason"].startswith(REFERENCE_KIND_PREFIXES) or ":" in doc["reason"] or not doc["offer_id"]
            or doc["base_version"] < 0):
        raise ReferenceVerdictError("reference_verdict_malformed", "values")
    if run_id is not None and doc["run_id"] != str(run_id):
        raise ReferenceVerdictError("reference_verdict_other_run")
    pub_hex = doc["pubkey_hex"]
    if pub_hex not in {str(p) for p in pubkeys}:
        raise ReferenceVerdictError("reference_verdict_unknown_signer")
    if pub_hex in {str(p) for p in home_pubkeys}:
        # a home that could sign the verdicts it names would verify its own word
        raise ReferenceVerdictError("reference_verdict_signed_by_a_home_key")
    try:
        VerifyKey(bytes.fromhex(pub_hex)).verify(signing_bytes(doc), bytes.fromhex(doc["sig_hex"]))
    except (BadSignatureError, ValueError) as exc:
        raise ReferenceVerdictError("reference_verdict_bad_signature") from exc
    return dict(doc)


def record_reference_names(record: Any) -> tuple[dict[int, int], dict[int, dict[str, int]]]:
    """(node -> strikes the record counts, node -> {verdict id -> strikes}) from a record's statistics."""
    totals: dict[int, int] = {}
    named: dict[int, dict[str, int]] = {}
    stats = getattr(record, "stats", None)
    if not isinstance(stats, Mapping):
        return totals, named
    for key, value in stats.items():
        key = str(key)
        try:
            if key.startswith(STAT_REFV):
                nid, _, vid = key[len(STAT_REFV):].partition(".")
                named.setdefault(int(nid), {})[str(vid)] = int(float(value or 0))
            elif key.startswith(STAT_REF) and float(value or 0.0) >= 1.0:
                totals[int(key[len(STAT_REF):])] = int(float(value))
        except ValueError:
            continue
    return totals, named


def _reason_kind(disposition: Any) -> str:
    d = str(disposition)
    if d.startswith("rejected:"):
        d = d.split("rejected:", 1)[1]
    return d.split(":", 1)[0]


def _retained_cids(offer: Mapping[str, Any] | None) -> dict[str, str] | None:
    """"<class>.<fresh|debt>" -> content id of an offer the relays still hold, or None when it is not held."""
    if not isinstance(offer, Mapping) or not isinstance(offer.get("lanes"), Mapping):
        return None
    out: dict[str, str] = {}
    for cls, lane in offer["lanes"].items():
        if not isinstance(lane, Mapping):
            continue
        for part in ("fresh", "debt"):
            cid = str(lane.get(f"{part}_cid") or "")
            if cid:
                out[f"{cls}.{part}"] = cid
    return out


def verdicts_are_required(sealed: Mapping[str, Any] | None, reference_verdicts: Any) -> bool:
    """The run seals `update_guards.reference_verdicts: true`, or the collector handed verdicts (a list,
    even an empty one). Neither: reference strikes are reported under no limit, as before this module."""
    return bool(isinstance(sealed, Mapping) and sealed.get(SEALED_SWITCH) is True) or reference_verdicts is not None


def check_reference_verdicts(
    sealed: Mapping[str, Any] | None,
    records_by_fragment: Mapping[int, Sequence[Any]],
    reference_verdicts: Sequence[Mapping[str, Any]] | None,
    *,
    run_id: str | None = None,
    home_pubkeys: Sequence[str] = (),
    retained_offers: Mapping[str, Mapping[str, Any]] | None = None,
    t_of: Mapping[tuple[int, int], int | None] | None = None,
    clock_bound_ms: int | None = None,
) -> tuple[list[Fault], dict[str, Any]]:
    """(the faults, a summary) for the reference machine strikes and refusals of a record chain. `sealed`
    is the run's `update_guards` map; `t_of` the ledger time of each record ((fragment, version) -> ms)."""
    sealed = dict(sealed or {})
    faults: list[Fault] = []
    pubkeys = [str(p) for p in (sealed.get("spot_validator_pubkeys") or ())]
    lag = int(sealed.get("max_version_lag", 0) or 0)
    retained = retained_offers or {}
    t_of = dict(t_of or {})
    by_id: dict[str, Mapping[str, Any]] = {}
    for v in reference_verdicts or ():
        try:
            by_id.setdefault(verdict_id(v), v)
        except Exception:  # noqa: BLE001 - a verdict that cannot even be hashed names nothing
            continue
    verified: dict[str, dict[str, Any]] = {}
    not_verifying = 0
    for vid, v in by_id.items():
        try:
            verified[vid] = verify_reference_verdict(v, pubkeys=pubkeys, home_pubkeys=home_pubkeys, run_id=run_id)
        except ReferenceVerdictError:
            not_verifying += 1
    summary: dict[str, Any] = {
        "required": True, "strikes_named_in_records": 0, "strikes_verified": 0, "refused_rows_of_a_reference_kind": 0,
        "refused_rows_verified": 0, "verdicts_given": len(by_id), "verdicts_given_that_do_not_verify": not_verifying,
    }
    rows: dict[tuple[int, int], Any] = {}
    for g, recs in records_by_fragment.items():
        for rec in recs or ():
            rows[(int(g), int(rec.version))] = rec

    def unit_row(v: Mapping[str, Any], naming: tuple[int, int] | None) -> tuple[Any, tuple[int, int]] | None:
        """The committed row the verdict's unit is, and its record's key; None when there is none."""
        g = int(v["fragment_id"])
        for u in range(int(v["base_version"]) + 1, int(v["base_version"]) + 2 + lag):
            rec = rows.get((g, u))
            if rec is None:
                continue
            for c in getattr(rec, "contributors", ()) or ():
                if (int(c.node_id) == int(v["node_id"]) and str(c.offer_id) == v["offer_id"]
                        and int(getattr(c, "incarnation", v["incarnation"])) == int(v["incarnation"])):
                    if naming is not None:
                        t_unit, t_name = t_of.get((g, u)), t_of.get(naming)
                        if t_unit is not None and t_name is not None and int(t_unit) > int(t_name):
                            continue                        # named before its unit's record was stamped
                    return c, (g, u)
        return None

    def offer_differs(v: Mapping[str, Any]) -> bool:
        held = _retained_cids(retained.get(str(v["offer_id"])))
        return held is not None and held != dict(v["offer_cids"])

    named_once: dict[str, tuple[int, int]] = {}
    for (g, u), rec in sorted(rows.items()):
        totals, named = record_reference_names(rec)
        for nid in sorted(set(totals) | set(named)):
            total, vids = int(totals.get(nid, 0)), named.get(nid, {})
            summary["strikes_named_in_records"] += total
            if sum(vids.values()) != total:
                faults.append((g, u, "guard_reference_strike_without_verdict",
                               f"{total} strike(s) of node {nid}, each of a named signed verdict ({STAT_REFV}{nid}.<verdict id>)",
                               f"verdicts named for {sum(vids.values())}", nid))
                continue
            ok = 0
            for vid, n in sorted(vids.items()):
                if vid in named_once:
                    faults.append((g, u, "guard_reference_verdict_named_twice",
                                   f"verdict {vid} named once (fragment {named_once[vid][0]} version {named_once[vid][1]})", "named again", nid))
                    continue
                named_once[vid] = (g, u)
                if vid not in by_id:
                    faults.append((g, u, "guard_reference_strike_without_verdict", f"the signed verdict {vid}", "not given to the checker", nid))
                    continue
                v = verified.get(vid)
                if v is None:
                    try:
                        verify_reference_verdict(by_id[vid], pubkeys=pubkeys, home_pubkeys=home_pubkeys, run_id=run_id)
                        why = "does not verify"
                    except ReferenceVerdictError as exc:
                        why = exc.reason
                    faults.append((g, u, "guard_reference_verdict_invalid",
                                   "a verdict that verifies against the sealed spot validator keys", why, nid))
                    continue
                if int(v["node_id"]) != nid or int(v["strikes"]) != int(n) or int(n) < 1:
                    faults.append((g, u, "guard_reference_verdict_not_of_this_strike", f"{n} strike(s) of node {nid}",
                                   f"{v['strikes']} strike(s) of node {v['node_id']}", nid))
                    continue
                if unit_row(v, (g, u)) is None:
                    faults.append((g, u, "guard_reference_verdict_names_no_committed_offer",
                                   f"a row of offer {v['offer_id']} of node {nid} in fragment {v['fragment_id']} at a version in "
                                   f"{v['base_version'] + 1}..{v['base_version'] + 1 + lag}, stamped no later than this record", "no such row", nid))
                    continue
                if offer_differs(v):
                    faults.append((g, u, "guard_reference_verdict_offer_differs", "the content ids of the offer the relays hold",
                                   "other content ids in the verdict", nid))
                    continue
                if clock_bound_ms is not None and t_of.get((g, u)) is not None and abs(int(v["decided_unix_ms"]) - int(t_of[(g, u)])) > int(clock_bound_ms):
                    faults.append((g, u, "guard_reference_verdict_time_outside_the_bound",
                                   f"decided within {int(clock_bound_ms)} ms of the record's ledger time {t_of[(g, u)]}", str(v["decided_unix_ms"]), nid))
                    continue
                ok += int(n)
            summary["strikes_verified"] += ok
        # 7. the rows this record refuses with a reference kind
        for c in getattr(rec, "contributors", ()) or ():
            kind = _reason_kind(getattr(c, "disposition", ""))
            if not str(getattr(c, "disposition", "")).startswith("rejected:") or not kind.startswith(REFERENCE_KIND_PREFIXES):
                continue
            summary["refused_rows_of_a_reference_kind"] += 1
            nid = int(c.node_id)
            found = False
            for v in verified.values():
                if (int(v["node_id"]) == nid and v["offer_id"] == str(c.offer_id) and v["reason"] == kind and int(v["fragment_id"]) == g
                        and int(v["base_version"]) < u <= int(v["base_version"]) + 1 + lag and not offer_differs(v)):
                    found = True
                    break
            if found:
                summary["refused_rows_verified"] += 1
            else:
                faults.append((g, u, "guard_reference_refusal_without_verdict",
                               f"a signed verdict of kind {kind} for offer {c.offer_id} of node {nid}", "none given that verifies", nid))
    return faults, summary
