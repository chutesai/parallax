"""The independent checker verifies each accepted offer's LEARNER signature (label an internal lane).

A checker that folds an offer "as the relays hold it" trusted the relays for whose offer it is and for the
numbers beside the packets (lane norms, token and step counts, grant ids). A learner signs its offer: the
packets by hash and, with the scalars bound, exactly those numbers and the envelope's control fields; and
the node id IS the key (derived from it). Both checkers now verify that signature on every retained offer
that carries its node-auth header and envelope, with their own reading of the rule, and can require it.

The learners here are the real signer (`LearnerTrunkAuth`), one key each; the home is the real home with
the real guards. What a learner signature cannot show a checker: that the key was admitted when the offer
arrived (a live session at the home; in no record).
"""
from __future__ import annotations

import importlib.util
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.wire import ids

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
RUN_ID = "check-learner-signatures"
ROUNDS = 3


def _signers(n: int, bind: bool) -> dict:
    out = {}
    for _ in range(n):
        sk = SigningKey.generate()
        pub = bytes(sk.verify_key)
        nid = node_id_for_pubkey(pub)
        out[nid] = LearnerTrunkAuth(run_id=RUN_ID, participant_id=ids.participant_id(pub), node_id=nid, seed=bytes(sk),
                                    pubkey=pub, home_pubkeys={}, bind_scalars=bind)
    return out


def _scene(tmp_path, bind: bool):
    signers = _signers(8, bind)
    nodes = tuple(sorted(signers))
    sc = SC.Scene(tmp_path, nodes, owner=nodes[0], run_id=RUN_ID, signers=signers)
    loud = nodes[4]
    for r in range(1, ROUNDS + 1):
        for fid in sc.fids:
            for nid in nodes:
                sc.offer(fid, nid, r, 6.0 if (nid == loud and fid == 0) else 1.0)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _scene(tmp_path_factory.mktemp("bound"), True)


@BOTH
def test_every_accepted_offer_s_learner_signature_is_verified(scene, which):
    rep, _state = scene.check(which, require_learner_signatures=True, require_whole_record_signatures=True)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual) for d in rep.divergences][:4]
    accepted = sum(1 for recs in scene.records.values() for rec in recs for c in rec.contributors if c.accepted)
    doc = rep.to_dict()
    assert accepted == 2 * ROUNDS * 8
    assert doc["learner_signatures_verified"] == accepted and doc["learner_signatures_binding_scalars"] == accepted


@BOTH
def test_a_signature_that_does_not_bind_the_scalars_is_counted_as_such(tmp_path, which):
    sc = _scene(tmp_path, False)
    rep, _state = sc.check(which, require_learner_signatures=True)
    doc = rep.to_dict()
    assert rep.exact and doc["learner_signatures_verified"] == 2 * ROUNDS * 8 and doc["learner_signatures_binding_scalars"] == 0


def _one_accepted(scene, fid=0, version=2, skip=0):
    rec = scene.records[fid][version - 1]
    return [c for c in rec.contributors if c.accepted][skip]


@BOTH
def test_a_lane_norm_changed_in_a_retained_offer_is_noticed(scene, which):
    """A relay halves the norm the learner signed for its rda lane (so the offer is no longer clipped or
    weighs differently). Before, the checker folded the relay's number and blamed the home."""
    row = _one_accepted(scene, skip=2)
    kept = dict(scene.retained[row.offer_id])
    kept["lanes"] = {c: (dict(ln, g_norm=float(ln["g_norm"]) * 0.5) if c == "rda" else ln) for c, ln in kept["lanes"].items()}
    retained = dict(scene.retained, **{row.offer_id: kept})
    rep, _state = _check_with(scene, which, retained)
    assert ("invalid_learner_signature", row.offer_id) in {(d.kind, d.offer_id) for d in rep.divergences}


def _check_with(scene, which, retained, **more):
    old = scene.retained
    scene.retained = retained
    try:
        return scene.check(which, **more)
    finally:
        scene.retained = old


@BOTH
def test_a_packet_swapped_in_a_retained_offer_is_noticed(scene, which):
    a, b = _one_accepted(scene, skip=1), _one_accepted(scene, skip=3)
    kept = dict(scene.retained[a.offer_id])
    other = scene.retained[b.offer_id]["lanes"]["avg"]
    kept["lanes"] = dict(kept["lanes"], avg=dict(kept["lanes"]["avg"], fresh=other["fresh"], fresh_cid=other["fresh_cid"]))
    rep, _state = _check_with(scene, which, dict(scene.retained, **{a.offer_id: kept}))
    assert ("invalid_learner_signature", a.offer_id) in {(d.kind, d.offer_id) for d in rep.divergences}


@BOTH
def test_an_offer_given_another_learner_s_header_is_noticed(scene, which):
    a, b = _one_accepted(scene, skip=1), _one_accepted(scene, skip=3)
    kept = dict(scene.retained[a.offer_id], auth=scene.retained[b.offer_id]["auth"])
    rep, _state = _check_with(scene, which, dict(scene.retained, **{a.offer_id: kept}))
    assert ("invalid_learner_signature", a.offer_id) in {(d.kind, d.offer_id) for d in rep.divergences}


@BOTH
def test_an_accepted_offer_without_its_header_is_refused_when_required(scene, which):
    a = _one_accepted(scene, skip=5)
    kept = {k: v for k, v in scene.retained[a.offer_id].items() if k not in ("auth", "envelope")}
    retained = dict(scene.retained, **{a.offer_id: kept})
    rep, _state = _check_with(scene, which, retained, require_learner_signatures=True)
    assert ("missing_learner_signature", a.offer_id) in {(d.kind, d.offer_id) for d in rep.divergences}
    rep2, _state = _check_with(scene, which, retained)
    assert rep2.exact
