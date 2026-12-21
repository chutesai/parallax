"""The independent checker verifies the home's signature over the WHOLE record (label an internal lane).

A home signs each record twice. The first signature covers the chain fields (run, epoch, fragment, version,
the two digests, the blob id, the kind). The second covers the term by name and every other field through
the hash of the record: the contributors with their weights, lane norms and guard pins, and the statistics
with the cohort evidence. The checker read only the first. A relay (trusted to be available, not to say who
wrote something) could then change a weight or a pin in a record it serves to a checker, and the checker
would blame the HOME for a record the home never wrote; or change a field the checker does not recompute and
have it taken as the home's.

Both checkers now verify the second signature of every record whose proof carries one, with their own
reading of the rule, and can require it of every record.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest

from mesh.runtime import trunk_home_map as HM
from mesh.runtime.backbone import trunk_home as th

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
NODES = tuple(range(1001, 1009))
ROUNDS = 3


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    sc = SC.Scene(tmp_path_factory.mktemp("scene"), NODES, owner=1001, run_id="check-whole-record")
    for r in range(1, ROUNDS + 1):
        for fid in sc.fids:
            for nid in NODES:
                sc.offer(fid, nid, r, 6.0 if (nid == 1005 and fid == 0) else 1.0)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


@BOTH
def test_every_record_s_whole_signature_is_verified(scene, which):
    rep, _state = scene.check(which, require_whole_record_signatures=True)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual) for d in rep.divergences][:4]
    assert rep.to_dict()["home_record_signatures_verified"] == 2 * ROUNDS


@BOTH
def test_a_statistic_changed_by_a_relay_is_noticed(scene, which):
    """`n_rejected` is recomputed by no checker: before, the altered record passed as the home's."""
    recs0 = list(scene.records[0])
    rec = recs0[1]
    recs0[1] = dc_replace(rec, stats=dict(rec.stats, n_rejected=float(rec.stats.get("n_rejected", 0.0)) + 3.0))
    rep, _state = scene.check(which, records={0: recs0, 1: scene.records[1]}, require_whole_record_signatures=True)
    assert ("invalid_home_record_signature", 0, 2) in {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
    # not required and the served form not given: counted, not judged (the checker may not hold the served form)
    rep2, _state = scene.check(which, records={0: recs0, 1: scene.records[1]})
    assert rep2.exact and rep2.to_dict()["home_record_signatures_not_verified"] == 1
    rep3, _state = scene.check(which, records={0: recs0, 1: scene.records[1]}, served_record_fields={})
    assert ("invalid_home_record_signature", 0, 2) in {(d.kind, d.fragment_id, d.version) for d in rep3.divergences}


@BOTH
def test_a_weight_changed_by_a_relay_is_not_blamed_on_the_home_alone(scene, which):
    recs0 = list(scene.records[0])
    rec = recs0[2]
    rows = list(rec.contributors)
    i = next(i for i, c in enumerate(rows) if c.accepted and int(c.node_id) == 1003)
    rows[i] = dc_replace(rows[i], weight=float(rows[i].weight) * 1.5)
    recs0[2] = dc_replace(rec, contributors=tuple(rows))
    rep, _state = scene.check(which, records={0: recs0, 1: scene.records[1]}, require_whole_record_signatures=True)
    kinds = {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
    assert ("invalid_home_record_signature", 0, 3) in kinds, kinds          # the record is not the one the home signed


@BOTH
def test_a_proof_without_the_whole_record_signature_is_refused_when_required(scene, which):
    proofs = {k: {a: b for a, b in p.items() if a not in ("term", "term_sig_hex")} if k == "1:2" else p
              for k, p in scene.proofs.items()}
    rep, _state = scene.check(which, proofs=proofs, require_whole_record_signatures=True)
    assert ("missing_home_record_signature", 1, 2) in {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
    rep2, _state = scene.check(which, proofs=proofs)                           # not required: nothing to check there
    assert rep2.exact and rep2.to_dict()["home_record_signatures_verified"] == 2 * ROUNDS - 1


@BOTH
def test_the_binding_to_the_sealed_home_map_is_restored_from_the_sealed_policy(scene, which):
    """A record as served names the sealed home map by digest; the record objects a checker is handed do
    not carry it. The home signs the served form. Here the home's own function makes the binding for a
    sealed map, the home's signer signs the served form, and the checker, given the record objects and the
    sealed policy only, verifies."""
    relays = "127.0.0.1:9500,127.0.0.1:9501"
    sealed_map = "0=127.0.0.1:9500,1=127.0.0.1:9501"
    binding = HM.home_map_binding(0, env={HM.MAP_ENV: sealed_map, "MESH_TRUNK_RELAYS": relays}, n_fragments=2)
    assert set(binding) == {"home_map_digest"}
    proofs = {}
    for fid, recs in scene.records.items():
        for rec in recs:
            served = {**th.check_record(rec), **binding}
            proofs[f"{fid}:{rec.version}"] = json.loads(scene.signer.record_proof_metadata(served)[0][1])
    rep, _state = scene.check(which, proofs=proofs, require_whole_record_signatures=True)
    assert not rep.exact and {d.kind for d in rep.divergences} == {"invalid_home_record_signature"}   # the policy seals no map
    old = dict(scene.lth)
    try:
        scene.lth["home_map"] = sealed_map
        rep, _state = scene.check(which, proofs=proofs, require_whole_record_signatures=True)
        assert rep.exact and rep.to_dict()["home_record_signatures_verified"] == 2 * ROUNDS
        scene.lth["home_map"] = "0=127.0.0.1:9501,1=127.0.0.1:9500"          # another map than the one signed for
        rep, _state = scene.check(which, proofs=proofs, require_whole_record_signatures=True)
        assert not rep.exact
    finally:
        scene.lth.clear()
        scene.lth.update(old)
    rep, _state = scene.check(which, proofs=proofs, require_whole_record_signatures=True, served_record_fields=binding)
    assert rep.exact                                                          # or the collector hands the fields over
