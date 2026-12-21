"""Spot validation as an independent checker sees it: every spot strike a record names is VERIFIED.

A record of a run that seals `update_guards.spot_validation: enforce` may carry
`guard.spot.<node>.<verdict id>` = strikes (`mesh/guards/recorded_ledger.py`). Those strikes move an
identity's standing (throttle, quarantine), so a checker must not take them on the home's word. Given
the verdicts (the files a home keeps under `spot_verdicts/`, or any other copy: they are self-certifying),
`check_spot_strikes` requires for every strike named in the chain:

  1. the run seals spot validation in mode "enforce", and the strike count is the sealed one;
  2. a verdict with that id was given, and it verifies against the sealed spot validator keys
     (`spot_verdict.verify_verdict`: signature, sample tag, the draw under the stated probability, and
     the judgement recomputed from the verdict's own numbers under the SEALED thresholds);
  3. the verdict is a mismatch of the node the strike names;
  4. the unit it names is an ACCEPTED contribution of that node in a committed UPDATE record of the
     chain (same fragment, version, incarnation, offer id);
  5. the verdict's beacon is the one that record's proof gives (when the proofs were given);
  6. the probability it was drawn under is the sealed base rate times the multiplier the round's own
     recorded ledger gives the identity (`spot_verdict.sample_weight`) and the identity's attestation
     class gives it. The class is NOT taken from the verdict: the caller gives an `attestation_view`
     (node id -> the class of its admission record); a verdict that says "unattested" when no view was
     given, or against the view, is a divergence;
  7. the record naming the strike was stamped after the record of the unit;
  8. no verdict is named twice in the chain.

Anything else is a divergence (`guard_spot_*`), exactly like a weight the rules do not give. There is no
"accepted unverified" outcome for a spot strike. What stays the spot validator's word is the replay
itself (TRUST_SPOT.md); a checker that has the retained offer and a replay backend can redo it.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from mesh.guards.spot_verdict import (
    ATTESTED_CLASSES, SpotVerdictError, beacon_from_proof, probability_ppm, sample_weight, verdict_id, verify_verdict,
)

Fault = tuple[int, int, str, str, str, int]      # (fragment, version, kind, expected, actual, node id)


def check_spot_strikes(
    index: Any,
    sealed: Mapping[str, Any] | None,
    records_by_fragment: Mapping[int, Sequence[Any]],
    record_proofs: Mapping[str, Mapping[str, Any]] | None,
    spot_verdicts: Sequence[Mapping[str, Any]] | None,
    *,
    run_id: str | None = None,
    attestation_view: Any = None,
) -> tuple[list[Fault], dict[str, Any]]:
    """(the faults, a summary) for the spot strikes named in a record chain; `index` is the checker's
    `RecordedLedgerIndex`, `sealed` the run's `update_guards` map."""
    sealed = dict(sealed or {})
    faults: list[Fault] = []
    strikes = list(getattr(index, "spot", ()) or ())
    by_id: dict[str, Mapping[str, Any]] = {}
    for v in spot_verdicts or ():
        try:
            by_id.setdefault(verdict_id(v), v)
        except Exception:  # noqa: BLE001 - a verdict that cannot even be hashed names nothing
            continue
    summary: dict[str, Any] = {
        "spot_validation": sealed.get("spot_validation", "off"),
        "strikes_named_in_records": len(strikes),
        "strikes_verified": 0,
        "verdicts_given": len(by_id),
        "mismatch_verdicts_given": 0,
        "mismatch_verdicts_no_record_names": [],
        "verdicts_given_that_do_not_verify": 0,
    }
    enforce = sealed.get("spot_validation") == "enforce"
    pubkeys = list(sealed.get("spot_validator_pubkeys") or ())
    rows: dict[tuple[int, int], Any] = {}
    for g, recs in records_by_fragment.items():
        for rec in recs or ():
            rows[(int(g), int(rec.version))] = rec
    named: dict[str, tuple[int, int]] = {}
    for g, u, sid, vid, n in strikes:
        nid = int(sid)
        if not enforce:
            faults.append((g, u, "guard_spot_strike_without_sealed_spot_validation",
                           "no guard.spot.<node>.<verdict> in any record: the run does not seal spot_validation 'enforce'",
                           f"node {sid} verdict {vid}", nid))
            continue
        if vid in named:
            faults.append((g, u, "guard_spot_strike_named_twice", f"verdict {vid} named once (fragment {named[vid][0]} version {named[vid][1]})",
                           "named again", nid))
            continue
        named[vid] = (g, u)
        want_n = int(sealed.get("spot_strikes_per_mismatch", 1))
        if int(n) != want_n:
            faults.append((g, u, "guard_spot_strike_count", f"{want_n} strike(s) per mismatch verdict (sealed)", str(n), nid))
            continue
        v = by_id.get(vid)
        if v is None:
            faults.append((g, u, "guard_spot_strike_without_verdict", f"the signed verdict {vid}", "not given to the checker", nid))
            continue
        try:
            v = verify_verdict(v, pubkeys=pubkeys, run_id=run_id, sealed=sealed)
        except SpotVerdictError as exc:
            faults.append((g, u, "guard_spot_verdict_invalid", "a verdict that verifies against the sealed spot validator keys", exc.reason, nid))
            continue
        if v["result"] != "mismatch" or int(v["node_id"]) != nid:
            faults.append((g, u, "guard_spot_verdict_not_a_mismatch_of_this_node", f"a mismatch of node {sid}",
                           f"{v['result']} of node {v['node_id']}", nid))
            continue
        unit_key = (int(v["fragment_id"]), int(v["record_version"]))
        rec = rows.get(unit_key)
        row = None
        if rec is not None and str(getattr(rec, "kind", "")) == "UPDATE":
            for c in getattr(rec, "contributors", ()) or ():
                if (int(c.node_id) == nid and str(c.offer_id) == v["offer_id"] and int(getattr(c, "incarnation", 0)) == int(v["incarnation"])
                        and str(c.disposition) == "accepted"):
                    row = c
                    break
        if row is None:
            faults.append((g, u, "guard_spot_verdict_names_no_accepted_offer",
                           f"an accepted offer {v['offer_id']} of node {sid} in fragment {unit_key[0]} version {unit_key[1]}", "no such row", nid))
            continue
        if record_proofs is not None:
            proof = record_proofs.get(f"{unit_key[0]}:{unit_key[1]}")
            got = beacon_from_proof(proof)
            if got != (v["beacon_kind"], v["beacon"]):
                faults.append((g, u, "guard_spot_verdict_beacon_differs", "the beacon of the unit's record proof",
                               "another value" if got is not None else "the record proof was not given or carries no whole-record signature", nid))
                continue
        aud = v.get("audit")
        if record_proofs is not None and isinstance(aud, Mapping) and aud.get("beacon"):
            # rule B of spot_audit: the selection a verdict states was computed with a beacon; it must be the
            # beacon of the record the marker (or the owed audit) names
            want_b = beacon_from_proof(record_proofs.get(f"{int(aud.get('marker_fragment', -1))}:{int(aud.get('marker_version', -1))}"))
            if want_b is None or want_b[1] != str(aud["beacon"]):
                faults.append((g, u, "guard_spot_verdict_audit_beacon_differs", "the beacon of the record the audit status names",
                               "another value" if want_b is not None else "that record's proof was not given or carries no whole-record signature", nid))
                continue
        attested = None
        if isinstance(attestation_view, Mapping) and isinstance(attestation_view.get("class_of_node"), Mapping):
            attestation_view = attestation_view["class_of_node"]      # the attestation lane's checker view, as it is
        if attestation_view is not None:
            cls_name = attestation_view(nid) if callable(attestation_view) else attestation_view.get(nid, attestation_view.get(str(nid)))
            attested = None if cls_name is None else (str(cls_name) in ATTESTED_CLASSES)
        elif "unattested" in v["weight_reasons"]:
            faults.append((g, u, "guard_spot_verdict_attestation_class_unverified",
                           "the attestation classes of the admission records (attestation_view)", "not given to the checker", nid))
            continue
        try:
            read = index.read(unit_key[0], unit_key[1], nid)
            weight, reasons = sample_weight(sealed, ramp_rounds=int(read.ramp_rounds), action=str(read.action), attested=attested)
        except Exception as exc:  # noqa: BLE001
            faults.append((g, u, "guard_spot_verdict_probability_differs", "a ledger read of the unit's round", f"{type(exc).__name__}: {exc}", nid))
            continue
        want_p = probability_ppm(int(sealed.get("spot_sample_rate_ppm", 0)), weight)
        if int(v["p_ppm"]) != want_p or sorted(reasons) != list(v["weight_reasons"]):
            faults.append((g, u, "guard_spot_verdict_probability_differs", f"{want_p} ppm for {sorted(reasons)} (sealed rate times the ledger's multiplier)",
                           f"{v['p_ppm']} ppm for {v['weight_reasons']}", nid))
            continue
        t_strike, t_unit = index.t_of.get((g, u)), index.t_of.get(unit_key)
        if t_strike is None or t_unit is None or not (int(t_strike) > int(t_unit)):
            faults.append((g, u, "guard_spot_strike_before_its_round", f"stamped after {t_unit} (the unit's record)", str(t_strike), nid))
            continue
        summary["strikes_verified"] += 1
    for vid, v in sorted(by_id.items()):
        try:
            ok = verify_verdict(v, pubkeys=pubkeys, run_id=run_id, sealed=sealed)
        except SpotVerdictError:
            summary["verdicts_given_that_do_not_verify"] += 1
            continue
        if ok["result"] == "mismatch":
            summary["mismatch_verdicts_given"] += 1
            if vid not in named and len(summary["mismatch_verdicts_no_record_names"]) < 256:
                summary["mismatch_verdicts_no_record_names"].append({"vid": vid, "node_id": ok["node_id"]})
    return faults, summary
