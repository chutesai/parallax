"""The independent check verifies a `guard_round_cap` refusal that follows captures the home admitted and
then replaced (ruling 5 with the growth lane's second approval).

Met on the kit (the growth lane's soaks, router fragment 23, before and after a learner restart): one
identity's records held `accepted`, `rejected:stale_generation` and two `rejected:guard_round_cap` rows
(`max_submissions_per_round` 2). The home's submission counter had counted the capture it later replaced
(recorded `stale_generation`); the checker's cause rule counted accepted and guard rows only, found 1 < 2,
left the refusals unverified, and past its limit of 2 reported `guard_unverified_refusals_over_the_limit`
(and, from it, `guard_reputation_factor_not_allowed`) against an honest home.

A record cannot say whether a `stale_generation` row was admitted and replaced (counted) or refused on
arrival behind a newer one (not counted), and nothing signed states the order of arrival. What is signed is
the learner's own order: the fragment generation under its signature (binding 2). The checker now counts a
`stale_generation` row of the same identity and incarnation, built on the same version, whose signed
generation is LOWER than the refused offer's: the identity provably made that submission of the round first.
Nothing else is counted: no row without the learner's signature over its generation.

Real home (`TrunkSyncer`), real guards, both checkers, the learners' own signers; here on an ordinary
fragment, where a newer generation replaces the identity's admitted offer the same way.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.participant.backends.synthetic import independent_oracle as IO
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.wire import ids

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
RUN_ID = "test-round-cap"
ROUNDS = 6
CAPTURES = 4                 # of the busy identity, a round, on fragment 0 (the sealed cap is 2)


def _signers(n: int, bind: bool = True) -> dict:
    out = {}
    for _ in range(n):
        sk = SigningKey.generate()
        pub = bytes(sk.verify_key)
        nid = node_id_for_pubkey(pub)
        out[nid] = LearnerTrunkAuth(run_id=RUN_ID, participant_id=ids.participant_id(pub), node_id=nid, seed=bytes(sk),
                                    pubkey=pub, home_pubkeys={}, bind_scalars=bind)
    return out


def _capture(sc, fid: int, nid: int, r: int, generation: int, k: int) -> str:
    """One more capture of `nid` for the open round, as its learner signs it: the scene's own offer with a
    fragment generation and a step of its own (so an offer id of its own)."""
    st = sc.states[fid]
    built = build_trunk_offer(
        seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24 + k, layout=sc.layouts[fid],
        run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
        tokens_in_window=SC.TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
        nominal_tokens_per_step=SC.TOKENS // 24, nominal_sequence=1, is_owner=(nid == sc.owner))
    envl = dc_replace(built.envelope, fragment_generation=int(generation))
    sc.hub.submit(envl, dict(built.packets))
    sc.acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
    env_d = th.to_plain(envl)
    header = dict(sc.signers[nid].submit_metadata(env_d, [(c_, k_, bytes(b_)) for (c_, k_), b_ in built.packets.items()]))
    sc.retained[envl.offer_id] = {
        "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
        "is_owner": nid == sc.owner, "grant_ids": (),
        "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                           "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                           "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
        "auth": json.loads(header["x-mesh-trunk-node-auth"]), "envelope": env_d}
    return envl.offer_id


def _scene(tmp_path, bind: bool = True):
    signers = _signers(8, bind)
    nodes = tuple(sorted(signers))
    sc = SC.Scene(tmp_path, nodes, owner=nodes[0], run_id=RUN_ID, signers=signers)
    sc.busy = nodes[3]
    generation = 0
    for r in range(1, ROUNDS + 1):
        for fid in sc.fids:
            for nid in nodes:
                if nid == sc.busy and fid == 0:
                    for k in range(CAPTURES):
                        generation += 1
                        _capture(sc, fid, nid, r, generation, k)
                        sc.tick(0.5)                  # the home takes each capture before the next is sent
                else:
                    sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _scene(tmp_path_factory.mktemp("captures"))


def _busy_rows(sc, rec) -> list[tuple[str, int, str]]:
    return [(str(c.disposition).split(":", 2)[1] if ":" in str(c.disposition) else str(c.disposition),
             int(c.fragment_generation), str(c.offer_id)) for c in rec.contributors if int(c.node_id) == sc.busy]


def test_the_home_counts_the_captures_it_replaced_and_refuses_the_rest(scene):
    """What the real home does: two captures admitted, each replaced by the next generation, the third and
    the fourth refused by the cap of 2."""
    assert len(scene.records[0]) == ROUNDS
    for rec in scene.records[0]:
        kinds = [k for k, _g, _o in _busy_rows(scene, rec)]
        assert kinds == ["stale_generation", "stale_generation", "guard_round_cap", "guard_round_cap"], kinds
        gens = [g for _k, g, _o in _busy_rows(scene, rec)]
        assert gens == sorted(gens)


@BOTH
def test_the_check_is_exact_and_leaves_no_round_cap_refusal_unverified(scene, which):
    rep, state = scene.check(which)
    assert rep.divergences == [] and rep.exact, sorted({d.kind for d in rep.divergences})
    assert scene.state_differences(state) == []
    unv = rep.unverified_refusals
    assert unv["contributors"] == {} and unv["refusals_accepted_unverified"] == 0, unv
    assert unv["refusals_whose_cause_is_in_the_record"] >= 2 * ROUNDS, unv


@BOTH
def test_a_learner_that_does_not_sign_its_generation_gives_the_check_nothing_to_count(tmp_path, which):
    """Binding 1 (the scalars, not the envelope's control fields): the generation is the home's word alone.
    The refusals stay unverified and past the limit they are reported, as before."""
    sc = _scene(tmp_path, bind=False)
    for nid, signer in sc.signers.items():
        assert signer is not None
    for kept in sc.retained.values():
        if isinstance(kept.get("auth"), dict) and kept["auth"].get("scalars_binding") == 2:
            pytest.skip("this tree's signer has no binding below 2")
    rep, _state = sc.check(which)
    assert ("guard_unverified_refusals_over_the_limit", sc.busy) in {(d.kind, int(d.node_id or 0)) for d in rep.divergences}


def _cause(sc, rec, row_offer_id: str, retained: dict) -> str:
    gp = IO.IndependentGuardPolicy.from_sealed(sc.sealed_guards) if hasattr(IO.IndependentGuardPolicy, "from_sealed") else None
    return IO.guard_refusal_cause(
        sc.sealed_guards, gp, "guard_round_cap", record=rec, node_id=sc.busy, offer=retained.get(row_offer_id),
        offer_version=None, retained=retained, run_id=RUN_ID, fragment_id=0, offer_id=row_offer_id)


def test_only_a_capture_signed_with_a_lower_generation_of_the_same_round_is_counted(scene):
    rec = scene.records[0][2]
    rows = _busy_rows(scene, rec)
    first, second, third, fourth = (o for _k, _g, o in rows)
    kept = dict(scene.retained)
    assert _cause(scene, rec, third, kept) == IO.CAUSE_SHOWN and _cause(scene, rec, fourth, kept) == IO.CAUSE_SHOWN

    # one replaced capture is gone from the relays: one is counted, 1 < 2
    assert _cause(scene, rec, third, {k: v for k, v in kept.items() if k != first}) == IO.CAUSE_UNKNOWN
    # the refused offer itself is gone: its generation is not known under any signature
    assert _cause(scene, rec, third, {k: v for k, v in kept.items() if k != third}) == IO.CAUSE_UNKNOWN

    def changed(oid: str, **env) -> dict:
        return dict(kept, **{oid: dict(kept[oid], envelope=dict(kept[oid]["envelope"], **env))})

    # a generation written into a retained envelope after the learner signed it: the signature does not hold
    assert _cause(scene, rec, third, changed(first, fragment_generation=0)) == IO.CAUSE_UNKNOWN
    high = int(kept[fourth]["envelope"]["fragment_generation"]) + 5
    assert _cause(scene, rec, third, changed(first, fragment_generation=high)) == IO.CAUSE_UNKNOWN
    # the header without the binding marker: the generation is not under the signature
    unbound = dict(kept, **{first: dict(kept[first], auth={k: v for k, v in kept[first]["auth"].items() if k != "scalars_binding"})})
    assert _cause(scene, rec, third, unbound) == IO.CAUSE_UNKNOWN
    # a replaced capture of ANOTHER round of the same identity, put in this one's place: another version
    other_round = _busy_rows(scene, scene.records[0][1])[0][2]
    swapped = {k: v for k, v in kept.items() if k != first}
    swapped[first] = kept[other_round]
    assert _cause(scene, rec, third, swapped) == IO.CAUSE_UNKNOWN
    # without the run's id nothing can be verified: as before this change
    assert IO.guard_refusal_cause(scene.sealed_guards, None, "guard_round_cap", record=rec, node_id=scene.busy,
                                  offer=kept[third], offer_version=None) == IO.CAUSE_UNKNOWN


def test_a_capture_signed_later_than_the_refused_one_is_not_counted(scene):
    """The learner's own order decides: seen from the FIRST replaced capture (had the home refused it), the
    later ones show nothing."""
    rec = scene.records[0][3]
    first = _busy_rows(scene, rec)[0][2]
    assert _cause(scene, rec, first, dict(scene.retained)) == IO.CAUSE_UNKNOWN
