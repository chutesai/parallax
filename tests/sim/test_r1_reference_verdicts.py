"""A reference machine's strike is verified by its signed verdict, not taken on the home's word
(design ruling 1 of design ruling, second half: the CHECKER side; mesh/guards/reference_verdict.py).

Before: `guard.ref.<node>` in a record is a number the home writes. A home can invent it for a learner
that sent nothing wrong, both checkers stay exact, and since the first half of the ruling the strike is
under no limit. With verdicts required, every strike must be covered by a verdict signed with a sealed
spot validator key (never a home key) whose unit is a row of a committed record.

The signer here is the TEST's own (a key no home holds): the reference machine's signer and the home's
naming of the verdict ids are not built in this lane, so the scenes where a verdict verifies use records
written by the test; the scenes through both checkers use a real home, whose records name no verdict.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from nacl.signing import SigningKey

from mesh.guards import reference_verdict as RV

_spec = importlib.util.spec_from_file_location("sec6_anchor_scene", Path(__file__).with_name("test_ledger_time_anchor.py"))
AN = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = AN
_spec.loader.exec_module(AN)

RUN = "ab" * 16
REF_SK, OTHER_SK, HOME_SK = SigningKey(bytes([1]) * 32), SigningKey(bytes([2]) * 32), SigningKey(bytes([3]) * 32)
REF_PUB, HOME_PUB = bytes(REF_SK.verify_key).hex(), bytes(HOME_SK.verify_key).hex()
SEALED = {"spot_validator_pubkeys": [REF_PUB], "max_version_lag": 2, "reference_verdicts": True}
CIDS = {"rda.fresh": "c1", "rda.debt": "c2"}
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])


def sign(sk=REF_SK, **over):
    """What a reference machine would sign (the test's signer; the format of the module's docstring)."""
    doc = {"v": 1, "kind": "reference_verdict", "run_id": RUN, "fragment_id": 0, "base_version": 4, "node_id": 7, "incarnation": 1,
           "offer_id": "offer-7", "offer_cids": dict(CIDS), "reason": "guard_loss_probe_regression", "strikes": 1,
           "stats": {"regression_ppm": 31000}, "decided_unix_ms": 1_700_000_005_000, "pubkey_hex": bytes(sk.verify_key).hex()}
    doc.update(over)
    doc["sig_hex"] = sk.sign(RV.signing_bytes(doc)).signature.hex()
    return doc


def row(node=7, offer="offer-7", disposition="accepted", incarnation=1):
    return SimpleNamespace(node_id=node, offer_id=offer, disposition=disposition, incarnation=incarnation)


def rec(version, rows=(), stats=None):
    return SimpleNamespace(version=version, kind="UPDATE", contributors=list(rows), stats=dict(stats or {}))


def chain(v, *, strikes=1, named=None, unit_version=5, naming_version=6, unit_rows=None):
    vid = RV.verdict_id(v)
    stats = {f"guard.ref.{v['node_id']}": float(strikes)}
    for k, n in (named if named is not None else {vid: strikes}).items():
        stats[f"guard.refv.{v['node_id']}.{k}"] = float(n)
    return {0: [rec(unit_version, unit_rows if unit_rows is not None else [row()]), rec(naming_version, [], stats)]}


def check(records, verdicts, **kw):
    kw.setdefault("run_id", RUN)
    kw.setdefault("home_pubkeys", [HOME_PUB])
    return RV.check_reference_verdicts(kw.pop("sealed", SEALED), records, verdicts, **kw)


def kinds(faults):
    return sorted({f[2] for f in faults})


def test_a_strike_with_its_signed_verdict_bound_to_a_committed_row_is_verified():
    v = sign()
    faults, summary = check(chain(v), [v], retained_offers={"offer-7": {"lanes": {"rda": {"fresh_cid": "c1", "debt_cid": "c2"}}}},
                            t_of={(0, 5): 1_700_000_000_000, (0, 6): 1_700_000_004_000}, clock_bound_ms=60_000)
    assert faults == [] and summary["strikes_named_in_records"] == 1 and summary["strikes_verified"] == 1


def test_a_strike_a_home_invents_is_a_fault_in_every_way_it_can_try():
    v = sign()
    # no verdict named; a verdict named but not given; given but signed by another key, by a HOME key, altered
    assert kinds(check(chain(v, named={}), [v])[0]) == ["guard_reference_strike_without_verdict"]
    assert kinds(check(chain(v), [])[0]) == ["guard_reference_strike_without_verdict"]
    forged = sign(OTHER_SK)
    assert kinds(check(chain(forged), [forged])[0]) == ["guard_reference_verdict_invalid"]
    by_home = sign(HOME_SK)
    faults, _ = check(chain(by_home), [by_home], sealed=dict(SEALED, spot_validator_pubkeys=[REF_PUB, HOME_PUB]))
    assert [(f[2], f[4]) for f in faults] == [("guard_reference_verdict_invalid", "reference_verdict_signed_by_a_home_key")]
    altered = dict(v, strikes=3)
    assert kinds(check(chain(altered, strikes=3), [altered])[0]) == ["guard_reference_verdict_invalid"]
    # more strikes than the verdict is worth; a verdict of another node; of another run
    assert kinds(check(chain(v, strikes=2, named={RV.verdict_id(v): 2}), [v])[0]) == ["guard_reference_verdict_not_of_this_strike"]
    other = sign(node_id=8)
    recs = {0: [rec(5, [row()]), rec(6, [], {"guard.ref.7": 1.0, f"guard.refv.7.{RV.verdict_id(other)}": 1.0})]}
    assert kinds(check(recs, [other])[0]) == ["guard_reference_verdict_not_of_this_strike"]
    assert kinds(check(chain(v), [v], run_id="cd" * 16)[0]) == ["guard_reference_verdict_invalid"]


def test_the_unit_must_be_a_row_of_a_committed_record():
    v = sign()
    # a learner that sent nothing: no row of that offer anywhere
    assert kinds(check(chain(v, unit_rows=[row(offer="another")]), [v])[0]) == ["guard_reference_verdict_names_no_committed_offer"]
    assert kinds(check(chain(v, unit_rows=[row(node=8)]), [v])[0]) == ["guard_reference_verdict_names_no_committed_offer"]
    # a row too far from the offer's base version (base 4, lag 2: versions 5..7)
    assert check(chain(v, unit_version=7, naming_version=8), [v])[0] == []
    assert kinds(check(chain(v, unit_version=8, naming_version=9), [v])[0]) == ["guard_reference_verdict_names_no_committed_offer"]
    # named by a record stamped before the unit's record
    assert kinds(check(chain(v), [v], t_of={(0, 5): 2_000, (0, 6): 1_000})[0]) == ["guard_reference_verdict_names_no_committed_offer"]
    # the offer the relays hold is not the one the verdict judged
    held = {"offer-7": {"lanes": {"rda": {"fresh_cid": "zz", "debt_cid": "c2"}}}}
    assert kinds(check(chain(v), [v], retained_offers=held)[0]) == ["guard_reference_verdict_offer_differs"]
    # decided far from the naming record's ledger time
    far = check(chain(v), [v], t_of={(0, 5): 1_700_000_000_000, (0, 6): 1_700_009_000_000}, clock_bound_ms=60_000)[0]
    assert kinds(far) == ["guard_reference_verdict_time_outside_the_bound"]


def test_a_verdict_counts_once_in_the_whole_chain():
    v = sign()
    vid = RV.verdict_id(v)
    stats = {"guard.ref.7": 1.0, f"guard.refv.7.{vid}": 1.0}
    recs = {0: [rec(5, [row()]), rec(6, [], stats)], 1: [rec(9, [], stats)]}
    faults, summary = check(recs, [v])
    assert kinds(faults) == ["guard_reference_verdict_named_twice"] and summary["strikes_verified"] == 1


def test_a_row_refused_with_a_reference_kind_needs_its_verdict():
    refused = row(disposition="rejected:guard_layer4_wrong_by_reference:cos=0.1")
    recs = {0: [rec(5, [refused, row(node=9, offer="o9", disposition="rejected:guard_stale")])]}
    faults, summary = check(recs, [])
    assert kinds(faults) == ["guard_reference_refusal_without_verdict"] and summary["refused_rows_of_a_reference_kind"] == 1
    v = sign(reason="guard_layer4_wrong_by_reference", strikes=0)
    faults, summary = check(recs, [v])
    assert faults == [] and summary["refused_rows_verified"] == 1
    assert kinds(check(recs, [sign(reason="guard_loss_probe_regression", strikes=0)])[0]) == ["guard_reference_refusal_without_verdict"]


def test_a_malformed_verdict_does_not_verify():
    good = sign()
    RV.verify_reference_verdict(good, pubkeys=[REF_PUB], home_pubkeys=[HOME_PUB], run_id=RUN)
    for bad in (dict(good, extra=1), {k: v for k, v in good.items() if k != "stats"}, sign(strikes=-1), sign(strikes=65),
                sign(reason="guard_stale"), sign(reason="guard_loss_probe:detail"), sign(stats={"x": 0.5}), sign(v=2),
                sign(kind="spot_verdict"), sign(offer_id=""), sign(offer_cids={"rda.fresh": 3})):
        with pytest.raises(RV.ReferenceVerdictError):
            RV.verify_reference_verdict(bad, pubkeys=[REF_PUB], home_pubkeys=[HOME_PUB], run_id=RUN)
    assert RV.verdicts_are_required({"reference_verdicts": True}, None) and RV.verdicts_are_required({}, [])
    assert not RV.verdicts_are_required({}, None) and not RV.verdicts_are_required({"reference_verdicts": False}, None)


# ---- through both checkers, against a real home ----
def _home_with_an_invented_strike(tmp_path, sealed_switch):
    """A real home with the recorded ledger and a sealed reference machine; in round 4 the HOME strikes an
    honest learner on its own word (the engine's reference strike, with nothing behind it)."""
    signers = AN._signers(6)
    nodes = tuple(sorted(signers))
    more = {"reference_verdicts": True} if sealed_switch else {}
    sc = AN.Scene(tmp_path, nodes, owner=nodes[0], run_id=AN.RUN_ID, signers=signers,
                  guard_overrides={"quarantine_duration_s": 60, "recorded_ledger": True, "loss_probe_enabled": True, **more})
    sc.guard.recorded._clock_ms = lambda: sc.now_ms()
    victim = nodes[-1]
    for r in range(1, 7):
        sc.round_no = r
        if r == 4:
            sc.guard._reference_rejection(str(victim), round_id=4000, reason="guard_loss_probe_regression")
        for fid in sc.fids:
            for nid in nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    named = sum(int(float(v)) for recs in sc.records.values() for rc in recs for k, v in (rc.stats or {}).items()
                if str(k) == f"guard.ref.{victim}")
    assert named >= 1, "the scene: the home's record names the strike"
    return sc, victim


@BOTH
def test_real_home_an_invented_reference_strike_passes_without_the_key_and_is_caught_with_it(tmp_path, which):
    sc, victim = _home_with_an_invented_strike(tmp_path / "plain", sealed_switch=False)
    quiet, _ = sc.check(which)
    assert quiet.exact, "without verdicts required nothing shows it (the open item of ruling 1)"
    assert "reference_verdicts" not in quiet.unverified_refusals
    # the collector hands the verdicts it has (none): the strike is a divergence
    rep, _ = sc.check(which, reference_verdicts=[])
    found = {(d.kind, d.node_id) for d in rep.divergences}
    assert ("guard_reference_strike_without_verdict", victim) in found and not rep.exact, sorted(found)
    # the run SEALS the key: the same, with no argument at all
    sealed, victim2 = _home_with_an_invented_strike(tmp_path / "sealed", sealed_switch=True)
    rep2, _ = sealed.check(which)
    found2 = {(d.kind, d.node_id) for d in rep2.divergences}
    assert ("guard_reference_strike_without_verdict", victim2) in found2 and not rep2.exact, sorted(found2)
    assert rep2.unverified_refusals["reference_verdicts"]["strikes_verified"] == 0


def test_the_key_is_proof_only_and_needs_the_recorded_ledger():
    from mesh.control import production_policy as PP, update_guards as UG
    from mesh.wire.status import DynError

    base = UG.public_v1_policy(recorded_ledger=True)
    assert "reference_verdicts" not in base and UG.validate_policy(dict(base, reference_verdicts=True))["reference_verdicts"] is True
    assert UG.UpdateGuardsPolicy.from_sealed(dict(base, reference_verdicts=True)) == UG.UpdateGuardsPolicy.from_sealed(base)
    for bad in (dict(UG.public_v1_policy(), reference_verdicts=True), dict(base, reference_verdicts=1)):
        with pytest.raises(DynError):
            UG.validate_policy(bad)
    assert PP.classify_key("update_guards.reference_verdicts").policy_class == PP.PolicyClass.PROOF_ONLY
    with pytest.raises(PP.ProductionPolicyError) as exc:
        PP._enforce_update_guards_production(dict(UG.public_v2_production_policy(), reference_verdicts=True), where="t", as_system_exit=False)
    assert exc.value.code == "REFUSED_PROOF_ONLY_KEY"
