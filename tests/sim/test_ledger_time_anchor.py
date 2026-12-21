"""The ledger time a record carries, held to a clock the home does not control (checker argument
`ledger_clock_bound_ms`).

`guard.t_ms` is the home's own clock and the chain only says it rises: a home that moves it 75 minutes
ahead erases an identity's strikes and quarantine at once, and one that lets it crawl a millisecond a
version keeps an identity quarantined for as many versions as it likes; both pass both checkers with no
divergence (external review of 2026-12-18, section 2.1, items 1 and 2). The learners sign a time of their
own into every offer; with the argument given, a record's ledger time must be within the bound of the
lower median of the times signed into its round's offers.

A real home with the real guards; every learner signs its offers with its own key at the scene's clock.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.wire import ids

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

RUN_ID = "sec6-ledger-time"
T0_MS = 1_700_000_000_000
BOUND_MS = 100_000
ROUNDS = 12
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])


def _signers(n: int) -> dict:
    out = {}
    for _ in range(n):
        sk = SigningKey.generate()
        pub = bytes(sk.verify_key)
        nid = node_id_for_pubkey(pub)
        out[nid] = LearnerTrunkAuth(run_id=RUN_ID, participant_id=ids.participant_id(pub), node_id=nid, seed=bytes(sk),
                                    pubkey=pub, home_pubkeys={}, bind_scalars=True)
    return out


class Scene(SC.Scene):
    """The scene of checker_scene.py with every learner signing at the scene's own clock."""

    def now_ms(self) -> int:
        return T0_MS + int(self.clk() * 1000)

    def offer(self, fid: int, nid: int, r: int, gain: float = 1.0) -> str:
        st = self.states[fid]
        built = build_trunk_offer(
            seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=self.layouts[fid],
            run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
            tokens_in_window=SC.TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
            nominal_tokens_per_step=SC.TOKENS // 24, nominal_sequence=1, is_owner=(nid == self.owner))
        envl = built.envelope
        if gain != 1.0:
            envl = dc_replace(envl, lanes=tuple(
                dc_replace(lp, g_norm=float(lp.g_norm) * gain) if lp.cls == "rda" else lp for lp in envl.lanes))
        self.hub.submit(envl, dict(built.packets))
        self.acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
        env_d = th.to_plain(envl)
        packets = [(c_, k_, bytes(b_)) for (c_, k_), b_ in built.packets.items()]
        header = dict(self.signers[nid].submit_metadata(env_d, packets, now_ms=self.now_ms()))
        self.retained[envl.offer_id] = {
            "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
            "is_owner": nid == self.owner, "grant_ids": (),
            "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                               "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                               "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
            "auth": json.loads(header["x-mesh-trunk-node-auth"]), "envelope": env_d,
        }
        return envl.offer_id


def _run(tmp_path, clock=None, sealed_bound=None):
    signers = _signers(6)
    nodes = tuple(sorted(signers))
    more = {} if sealed_bound is None else {"ledger_clock_bound_ms": int(sealed_bound), "max_clock_skew_ms": 50_000}
    sc = Scene(tmp_path, nodes, owner=nodes[0], run_id=RUN_ID, signers=signers,
               guard_overrides={"quarantine_duration_s": 60, "recorded_ledger": True, **more})
    honest = lambda: sc.now_ms()                                     # noqa: E731
    sc.guard.recorded._clock_ms = honest if clock is None else (lambda: clock(sc, honest()))
    for r in range(1, ROUNDS + 1):
        sc.round_no = r
        for fid in sc.fids:
            for nid in nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("honest"))


@BOTH
def test_the_honest_home_is_inside_the_bound_in_every_record(honest, which):
    rep, _state = honest.check(which, ledger_clock_bound_ms=BOUND_MS)
    assert rep.exact and rep.divergences == [], [(d.kind, d.expected, d.actual) for d in rep.divergences][:3]
    anchor = rep.unverified_refusals["ledger_time_anchor"]
    assert anchor == {"bound_ms": BOUND_MS, "records_anchored": 2 * ROUNDS, "records_without_an_anchor": 0,
                      "records_outside_the_bound": 0}
    # without the argument the report is what it was
    rep2, _ = honest.check(which)
    assert rep2.exact and "ledger_time_anchor" not in rep2.unverified_refusals


def _kinds(rep):
    return {(d.kind, d.fragment_id, d.version) for d in rep.divergences}


@BOTH
def test_a_home_that_moves_its_ledger_clock_75_minutes_ahead_is_caught(tmp_path, which):
    """The strikes of an hour and a quarantine of 15 minutes are gone at once for whoever the home likes."""
    sc = _run(tmp_path, clock=lambda s, t: t + (4_504_000 if getattr(s, "round_no", 0) >= 7 else 0))
    quiet, _ = sc.check(which)
    assert quiet.exact, "without the anchor nothing in the chain shows it (the defect)"
    rep, _ = sc.check(which, ledger_clock_bound_ms=BOUND_MS)
    found = _kinds(rep)
    assert ("guard_ledger_time_not_anchored", 0, 7) in found and ("guard_ledger_time_not_anchored", 1, 7) in found, sorted(found)
    assert not any(v < 7 for k, _f, v in found if k == "guard_ledger_time_not_anchored")
    assert rep.unverified_refusals["ledger_time_anchor"]["records_outside_the_bound"] == 2 * (ROUNDS - 6)


@BOTH
def test_a_home_whose_ledger_clock_crawls_a_millisecond_a_stamp_is_caught(tmp_path, which):
    """A quarantine that lasts 900 seconds of ledger time lasts 900,000 versions of real time."""
    ticks = [0]

    def crawl(_s, _t):
        ticks[0] += 1
        return T0_MS + ticks[0]

    sc = _run(tmp_path, clock=crawl)
    quiet, _ = sc.check(which)
    assert quiet.exact, "without the anchor nothing in the chain shows it (the defect)"
    rep, _ = sc.check(which, ledger_clock_bound_ms=BOUND_MS)
    late = [v for k, _f, v in _kinds(rep) if k == "guard_ledger_time_not_anchored"]
    assert late and max(late) == ROUNDS and rep.unverified_refusals["ledger_time_anchor"]["records_outside_the_bound"] >= 2


# ---- the bound as a sealed key (design ruling 5 of design ruling): update_guards.ledger_clock_bound_ms ----
@BOTH
def test_the_sealed_bound_is_read_by_the_checker_without_an_argument(tmp_path, which):
    """A real home under a run that SEALS the bound: the home does what it did (the key changes nothing in
    it), and each checker anchors every record from the sealed block alone."""
    plain = _run(tmp_path / "plain")
    sealed = _run(tmp_path / "sealed", sealed_bound=BOUND_MS)
    assert sealed.sealed_guards["ledger_clock_bound_ms"] == BOUND_MS and "ledger_clock_bound_ms" not in plain.sealed_guards
    for fid in sealed.fids:                                          # same rounds, same versions as without the key
        assert len(sealed.records[fid]) == len(plain.records[fid]) == ROUNDS
        assert [r.kind for r in sealed.records[fid]] == [r.kind for r in plain.records[fid]]
    rep, _ = sealed.check(which)
    assert rep.exact and rep.divergences == [], [(d.kind, d.expected, d.actual) for d in rep.divergences][:3]
    assert rep.unverified_refusals["ledger_time_anchor"] == {
        "bound_ms": BOUND_MS, "records_anchored": 2 * ROUNDS, "records_without_an_anchor": 0, "records_outside_the_bound": 0}


@BOTH
def test_a_home_ahead_of_the_sealed_bound_is_caught_without_an_argument(tmp_path, which):
    sc = _run(tmp_path, clock=lambda s, t: t + (4_504_000 if getattr(s, "round_no", 0) >= 7 else 0), sealed_bound=BOUND_MS)
    rep, _ = sc.check(which)
    found = _kinds(rep)
    assert ("guard_ledger_time_not_anchored", 0, 7) in found and ("guard_ledger_time_not_anchored", 1, 7) in found, sorted(found)


def test_the_key_is_sealed_only_with_the_recorded_ledger_and_in_range():
    from mesh.control import update_guards as UG
    from mesh.wire.status import DynError

    base = UG.public_v1_policy(recorded_ledger=True)
    assert "ledger_clock_bound_ms" not in base and "ledger_clock_bound_ms" not in UG._DEFAULTS      # absent: the block is what it was
    assert UG.validate_policy(dict(base, ledger_clock_bound_ms=600_000))["ledger_clock_bound_ms"] == 600_000
    assert UG.UpdateGuardsPolicy.from_sealed(dict(base, ledger_clock_bound_ms=600_000)) == UG.UpdateGuardsPolicy.from_sealed(base)
    for bad in (dict(UG.public_v1_policy(), ledger_clock_bound_ms=600_000),                         # no recorded ledger
                dict(base, ledger_clock_bound_ms=10), dict(base, ledger_clock_bound_ms=True),
                dict(base, ledger_clock_bound_ms="600000"), dict(base, ledger_clock_bound_ms=10**12),
                dict(base, ledger_clock_bound_ms=base["max_clock_skew_ms"] - 1)):                   # tighter than a learner's allowed skew
        with pytest.raises(DynError):
            UG.validate_policy(bad)


def test_the_key_is_proof_only_and_refused_in_production():
    from mesh.control import production_policy as PP, update_guards as UG

    row = PP.classify_key("update_guards.ledger_clock_bound_ms")
    assert row.policy_class == PP.PolicyClass.PROOF_ONLY
    # (the block a production launch seals: the profile plus the keys and the name of the shape's calibration
    # record, REQUIRED in production since the rulings with design ruling)
    good = PP.production_update_guards_for_shape("fine3_p20_e96_k10_f7168")
    PP._enforce_update_guards_production(good, where="t", as_system_exit=False)
    with pytest.raises(PP.ProductionPolicyError) as exc:
        PP._enforce_update_guards_production(dict(good, ledger_clock_bound_ms=600_000), where="t", as_system_exit=False)
    assert exc.value.code == "REFUSED_PROOF_ONLY_KEY" and "ledger_clock_bound_ms" in str(exc.value)
