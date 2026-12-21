"""The independent checker and sealed ``legacy_trunk_home.signed_terms``.

Before this lane the checker verified the home's signature on every record (the term by name) and said
nothing about WHO was allowed to sign at that term: a record honestly signed by a sealed home at a term
the validators granted to another home, or to nobody, passed. Now, for a run that seals the key and a
caller that gives the validator set, every record that comes with a home proof must come with the grant
of its term to the home key that signed it, signed by a quorum of the validators; the check is written
here from the grant's bytes (no code of the term authority).

The run under the checker is the one of ``test_independent_oracle_mutations.py`` (the real home engine,
4 fragments, 3 rounds, records signed by the home's real key); the validators are three keys of this
file, each used only to sign what an honest term signer signs.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

from mesh.control import open_admission as OA
from mesh.participant.backends.synthetic import independent_oracle as IO
from mesh.runtime import trunk_term_grant as TG
from mesh.wire import cbor
from tests.sim.test_independent_oracle_mutations import _build_real_home_run

BINDING = {"run_id": "test-independent-oracle-run", "run_genesis_id": "2" * 64, "lineage_id": "3" * 64}


def _grant(seeds: dict[str, bytes], *, fragment: int, term: int, holder: int, home_pub: bytes, binding=BINDING,
           signers=None) -> str:
    payload = {"v": 1, **binding, "fragment": int(fragment), "term": int(term), "holder_id": int(holder),
               "home_pubkey": bytes(home_pub), "issued_at_ms": 1_700_000_000_000, "prev_term": 0, "prev_sha256": TG.NO_PREV}
    body = TG.DOMAIN_GRANT + cbor.encode(payload)
    sigs = [{"validator_id": v, "sig": OA.sign_bytes(seeds[v], body)} for v in sorted(signers or seeds)]
    return base64.b64encode(cbor.encode({"payload": payload, "signatures": sigs})).decode("ascii")


def _scene(tmp_path: Path, n_validators: int = 3, threshold: int = 2):
    data = _build_real_home_run(tmp_path, n_rounds=3, n_contributors=4)
    seeds = {f"val-{i:02d}": os.urandom(32) for i in range(n_validators)}
    vset = ({v: OA.public_from_seed(s) for v, s in seeds.items()}, threshold)
    home_pub = bytes.fromhex(data["sealed_policy"]["home_pubkeys"]["100"])
    data["sealed_policy"] = dict(data["sealed_policy"], signed_terms=True)
    proofs = {k: dict(p) for k, p in data["record_proofs"].items()}
    for key, proof in proofs.items():
        fid, version = (int(x) for x in key.split(":"))
        rec = next(r for r in data["records_by_fragment"][fid] if int(r.version) == version)
        proof["grant_b64"] = _grant(seeds, fragment=fid, term=int(rec.term), holder=100, home_pub=home_pub,
                                    signers=sorted(seeds)[:threshold])
    data["record_proofs"] = proofs
    return data, seeds, vset, home_pub


def _check(data, vset, **more):
    return IO.verify_fleet_independent(
        genesis_dir=data["genesis_dir"], sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"], record_proofs=data["record_proofs"],
        submissions=data["submissions"], learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"], owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True, require_all_fragments_advancing=True, seed=42,
        validator_sets=[vset], run_binding=BINDING, **more)


def test_every_record_of_a_signed_terms_run_is_checked_against_its_grant(tmp_path):
    data, _seeds, vset, _home = _scene(tmp_path)
    rep = _check(data, vset)
    assert rep.exact, rep.first_divergence
    assert rep.home_proofs_verified == 12 and rep.term_grants_verified == 12
    assert rep.to_dict()["term_grants_verified"] == 12


def test_three_of_four_validators(tmp_path):
    data, _seeds, vset, _home = _scene(tmp_path, n_validators=4, threshold=3)
    rep = _check(data, vset)
    assert rep.exact and rep.term_grants_verified == 12, rep.first_divergence


def test_a_record_without_a_grant_is_a_named_divergence(tmp_path):
    data, _seeds, vset, _home = _scene(tmp_path)
    del data["record_proofs"]["2:2"]["grant_b64"]
    rep = _check(data, vset)
    assert not rep.exact
    assert [(d.kind, d.fragment_id, d.version) for d in rep.divergences] == [("term_not_granted", 2, 2)]
    assert "no grant" in rep.divergences[0].actual


def test_a_grant_to_another_home_does_not_cover_the_home_that_signed(tmp_path):
    """The split one compromised relay can make without signed terms: an honest home signs at a term that
    belongs to another home. With the key sealed the checker names it."""
    data, seeds, vset, _home = _scene(tmp_path)
    other_home = OA.public_from_seed(os.urandom(32))
    data["record_proofs"]["1:3"]["grant_b64"] = _grant(seeds, fragment=1, term=1, holder=101, home_pub=other_home)
    rep = _check(data, vset)
    assert [(d.kind, d.fragment_id, d.version) for d in rep.divergences] == [("term_not_granted", 1, 3)]
    assert "home 101" in rep.divergences[0].actual


def test_a_grant_the_validators_did_not_sign_is_refused(tmp_path):
    data, seeds, vset, home = _scene(tmp_path)
    attacker = {v: os.urandom(32) for v in seeds}                       # the validators' ids, the attacker's keys
    data["record_proofs"]["0:1"]["grant_b64"] = _grant(attacker, fragment=0, term=1, holder=100, home_pub=home)
    one = sorted(seeds)[:1]                                             # one genuine validator: not a quorum
    data["record_proofs"]["3:1"]["grant_b64"] = _grant(seeds, fragment=3, term=1, holder=100, home_pub=home, signers=one)
    rep = _check(data, vset)
    got = sorted((d.kind, d.fragment_id, d.version) for d in rep.divergences)
    assert got == [("term_not_granted", 0, 1), ("term_not_granted", 3, 1)], got
    assert all("not a quorum" in d.actual for d in rep.divergences)


def test_a_grant_of_another_run_fragment_or_term_is_refused(tmp_path):
    data, seeds, vset, home = _scene(tmp_path)
    data["record_proofs"]["0:1"]["grant_b64"] = _grant(seeds, fragment=0, term=1, holder=100, home_pub=home,
                                                       binding=dict(BINDING, run_id="another-run"))
    data["record_proofs"]["1:1"]["grant_b64"] = _grant(seeds, fragment=2, term=1, holder=100, home_pub=home)
    data["record_proofs"]["2:1"]["grant_b64"] = _grant(seeds, fragment=2, term=9, holder=100, home_pub=home)
    rep = _check(data, vset)
    assert sorted((d.kind, d.fragment_id, d.version) for d in rep.divergences) == [
        ("term_not_granted", 0, 1), ("term_not_granted", 1, 1), ("term_not_granted", 2, 1)]


def test_two_grants_of_one_term_are_named(tmp_path):
    """Two of three validators tolerate one that is down, not one that lies: a second grant of one term,
    with another payload, is what a compromised validator can sign. The checker names it."""
    data, seeds, vset, home = _scene(tmp_path)
    payload_other = dict(BINDING)
    second = _grant(seeds, fragment=0, term=1, holder=100, home_pub=home, binding=payload_other, signers=sorted(seeds)[1:])
    # the same fragment and term, another statement (another time of issue)
    doc = cbor.decode(base64.b64decode(second), max_size=8192)
    doc["payload"]["issued_at_ms"] += 1
    body = TG.DOMAIN_GRANT + cbor.encode(doc["payload"])
    doc["signatures"] = [{"validator_id": v, "sig": OA.sign_bytes(seeds[v], body)} for v in sorted(seeds)[1:]]
    data["record_proofs"]["0:2"]["grant_b64"] = base64.b64encode(cbor.encode(doc)).decode("ascii")
    rep = _check(data, vset)
    assert [(d.kind, d.fragment_id, d.version) for d in rep.divergences] == [("term_granted_twice", 0, 2)]


def test_a_set_whose_threshold_is_not_a_majority_grants_nothing(tmp_path):
    data, _seeds, vset, _home = _scene(tmp_path, n_validators=4, threshold=2)
    rep = _check(data, vset)
    assert not rep.exact and all(d.kind == "term_not_granted" for d in rep.divergences) and len(rep.divergences) == 12


def test_without_the_sealed_key_or_without_a_validator_set_nothing_is_checked(tmp_path):
    data, _seeds, vset, _home = _scene(tmp_path)
    del data["record_proofs"]["2:2"]["grant_b64"]
    rep = IO.verify_fleet_independent(
        genesis_dir=data["genesis_dir"], sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"], record_proofs=data["record_proofs"],
        submissions=data["submissions"], learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"], owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True, require_all_fragments_advancing=True, seed=42)
    assert rep.exact and rep.term_grants_verified == 0 and "term_grants_verified" not in rep.to_dict()
    unsealed = dict(data, sealed_policy={k: v for k, v in data["sealed_policy"].items() if k != "signed_terms"})
    rep = _check(unsealed, vset)
    assert rep.exact and rep.term_grants_verified == 0
