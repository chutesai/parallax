"""Spot validation sealed, a REAL trunk home, and both independent checkers: the run still checks exact.

The home is the real `TrunkSyncer` with the real update guards on two fragments (the shared scene of
`checker_scene.py`), with grant scope, the recorded ledger and `spot_validation: enforce` sealed. The spot
validator is its own process with its own key. One learner stops doing the work from round 2 on (its
offers look like honest ones: same builder, same norm and sparsity, not the granted window). The scene:

  rounds 1 to 4   everybody is accepted; no existing guard sees anything
  (the spot validator answers)
  round 5         the home reads the verdicts; a strike counts only from the record that names it
  round 6         one record names the mismatch verdicts (`guard.spot.<node>.<verdict id>`)
  rounds 7 to 9   the cheat is refused as quarantined: by the home and, derived from the chain, by the checker

Both checkers (the simulator's and the launch kit's) must find the run EXACT, bit for bit, with every spot
strike verified against its signed verdict, and must NOT find it exact when the verdicts are withheld, when
a home strikes an honest learner, or when a home spares the cheat.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

from mesh.guards import recorded_ledger as RL  # noqa: E402
from mesh.guards.grant_citation import window_content_key  # noqa: E402
from mesh.guards.intake import CompletedGrantRecord  # noqa: E402
from mesh.guards.reference_queue import ReferenceSpool  # noqa: E402
from mesh.guards.spot_home import SpotHome, SpotOfferStore, load_kept_verdicts  # noqa: E402
from mesh.guards.spot_verdict import beacon_from_proof, verdict_id  # noqa: E402
from mesh.participant.backends.synthetic.payloads import build_trunk_offer  # noqa: E402
from mesh.runtime.backbone import trunk_home as th  # noqa: E402
from ops.a1 import genesis_manifest as gm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
NODES = tuple(range(1001, 1009))
CHEAT = 1008
T0_MS = 1_700_000_000_000
TOKENS = SC.TOKENS


class SpotScene(SC.Scene):
    """The shared scene with grant citations (one granted window per offer) and spot validation attached."""

    def __init__(self, tmp_path: Path, pub: str) -> None:
        super().__init__(tmp_path, NODES, owner=1001, run_id="spot-exact", guard_overrides={
            "quarantine_duration_s": 600, "recorded_ledger": True, "enforce_grant_scope": True, "require_grant_ids": True,
            "spot_validation": "enforce", "spot_validator_pubkeys": [pub], "spot_sample_rate_ppm": 1_000_000, "spot_exact": True,
            "spot_strikes_per_mismatch": 2})
        self.guard.recorded._clock_ms = lambda: T0_MS + int(self.clk() * 1000)
        for nid in NODES:
            self.guard.grants.register_identity_alias(f"pid-{nid}", str(nid))
        self.tmp = tmp_path
        manifest = gm.load_manifest(self.genesis_dir)
        root = tmp_path / "spool" / "home-0" / "spot"
        self.store = SpotOfferStore(root / "offers", views={f: gm.class_views_of(manifest, f) for f in self.fids})
        self.home.offer_capture = self.store
        spot = SpotHome(self.guard.policy, ReferenceSpool(root), state_dir=str(tmp_path / "home_state"))
        (tmp_path / "home_state").mkdir(exist_ok=True)
        spot.run_id = self.run_id
        spot.offers_dir, spot.offer_store = str(self.store.directory), self.store
        spot.beacon_fn = lambda _fid, rec: beacon_from_proof(json.loads(self.signer.record_proof_metadata(th.check_record(rec))[0][1]))
        self.guard.attach_spot(spot)
        self.spot = spot
        self.grant_records: dict[str, dict] = {}
        self.n_grants = 0

    def offer(self, fid: int, nid: int, r: int, gain: float = 1.0, *, cheat: bool = False) -> str:  # noqa: ARG002
        st = self.states[fid]
        self.n_grants += 1
        gid = f"range-{nid}-{fid}-{r}"
        iv = {"kind": "canon_range", "manifest_revision": 1, "member": "m0", "epoch": 0, "rank_start": self.n_grants,
              "rank_end": self.n_grants + 1, "block_indices": [self.n_grants], "part_tokens": [TOKENS]}
        order = 1000 * r + 10 * (nid - 1000) + fid
        self.grant_records[gid] = {"participant_id": f"pid-{nid}", "completed": True, "completed_tokens": TOKENS, "completion_order": order}
        self.guard.grants.record_grant_record(CompletedGrantRecord(
            range_id=gid, participant_id=f"pid-{nid}", incarnation=1, token_count=TOKENS, completed_tokens=TOKENS,
            completed_parts=1, completed=True, completion_order=order, visit_interval=iv))
        key = f"nothing:{nid}:{fid}:{r}" if cheat else window_content_key(iv, st.version, steps=24)
        built = build_trunk_offer(
            seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=self.layouts[fid],
            run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
            tokens_in_window=TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
            nominal_tokens_per_step=TOKENS // 24, nominal_sequence=1, is_owner=(nid == self.owner), grant_ids=(gid,), content_key=key)
        envl = built.envelope
        self.hub.submit(envl, dict(built.packets))
        self.acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
        self.retained[envl.offer_id] = {
            "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
            "is_owner": nid == self.owner, "grant_ids": (gid,),
            "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                               "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                               "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
        }
        return envl.offer_id

    def rounds(self, first: int, last: int) -> None:
        for r in range(first, last + 1):
            for fid in self.fids:
                for nid in self.nodes:
                    self.offer(fid, nid, r, cheat=(nid == CHEAT and r >= 2))
            for fid in self.fids:
                self.until(fid, r)

    def verdicts(self) -> list[dict]:
        return load_kept_verdicts(self.tmp / "home_state" / "spot_verdicts")

    def check_spot(self, which: str, *, verdicts=None, records=None, proofs=None):
        return self.check(which, records=records, proofs=proofs, grant_records=self.grant_records,
                          grant_identities={n: f"pid-{n}" for n in NODES},
                          spot_verdicts=(self.verdicts() if verdicts is None else verdicts))


def _keygen(tmp_path: Path) -> tuple[Path, str]:
    key = tmp_path / "spot_validator.key"
    out = subprocess.run([sys.executable, "-m", "mesh.guards.spot_validator", "--spool-root", str(tmp_path / "x"), "--key-file", str(key), "--keygen"],
                         cwd=REPO, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    return key, out.stdout.strip()


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("spot_scene")
    key, pub = _keygen(tmp)
    sc = SpotScene(tmp, pub)
    sc.rounds(1, 4)
    proc = subprocess.run(
        [sys.executable, "-m", "mesh.guards.spot_validator", "--spool-root", str(tmp / "spool"), "--key-file", str(key), "--backend", "synthetic",
         "--genesis-dir", str(sc.genesis_dir), "--seed", "42", "--status-out", str(tmp / "spot_status.json"), "--once"],
        cwd=REPO, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    sc.status = json.loads((tmp / "spot_status.json").read_text())
    sc.rounds(5, 9)
    return sc


def _row(rec, nid):
    return next((c for c in rec.contributors if int(c.node_id) == nid), None)


def test_the_cheat_passes_every_existing_guard_until_a_record_names_its_verdicts(scene):
    st = scene.status["stats"]
    assert st["requests"] == 8 and st["units_drawn"] == 8 * len(NODES) and st["could_not_replay"] == 0, st
    assert st["mismatch"] == 6 and st["match"] == 8 * len(NODES) - 6         # rounds 2, 3, 4 on two fragments
    verdicts = scene.verdicts()
    assert sorted({v["node_id"] for v in verdicts if v["result"] == "mismatch"}) == [CHEAT]
    assert all(v["stats"]["rda"]["exact"] == 1 for v in verdicts if v["result"] == "match")
    named = {(fid, int(rec.version)): {k: v for k, v in rec.stats.items() if k.startswith(RL.STAT_SPOT)}
             for fid in scene.fids for rec in scene.records[fid] if any(k.startswith(RL.STAT_SPOT) for k in rec.stats)}
    # ONE record names the six verdicts, two strikes each; no verdict is named twice although two fragments
    # close side by side. It is the first record stamped after the home read the answers (round 5 or 6).
    assert len(named) == 1 and next(iter(named))[1] in (5, 6), named
    (n_fid, n_ver), spot = next(iter(named.items()))
    refused = 0
    for fid in scene.fids:
        for rec in scene.records[fid]:
            disp = str(_row(rec, CHEAT).disposition)
            read_it = int(RL.record_stamp(rec)[1].get(n_fid, 0)) >= n_ver      # this round's merge read the naming record
            if read_it:
                assert disp.startswith("rejected:guard_quarantined"), (fid, rec.version, disp)
                refused += 1
            else:
                assert disp == "accepted", (fid, rec.version, disp)          # nothing existing saw anything
            for nid in NODES[:-1]:
                assert str(_row(rec, nid).disposition) == "accepted", (fid, rec.version, nid)
    assert refused >= 6
    assert set(spot) == {RL.spot_stat_key(CHEAT, verdict_id(v)) for v in verdicts if v["result"] == "mismatch"} and set(spot.values()) == {2.0}
    assert scene.guard.recorded.pending_spot == {}


@BOTH
def test_the_run_checks_exact_with_every_spot_strike_verified(scene, which):
    rep, state = scene.check_spot(which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.node_id, d.expected[:120], d.actual[:80]) for d in rep.divergences][:6]
    assert scene.state_differences(state) == []
    doc = rep.to_dict()
    spot = doc["unverified_refusals"]["spot_validation"]
    assert spot["strikes_named_in_records"] == 6 == spot["strikes_verified"] and spot["mismatch_verdicts_no_record_names"] == []
    assert doc["unverified_refusals"]["refusals_accepted_unverified"] == 0
    assert doc["guard_notes"]["quarantine_refusals_derived"] >= 6            # the rounds after the naming record, on two fragments


@BOTH
def test_withheld_verdicts_are_not_taken_on_the_homes_word(scene, which):
    rep, _ = scene.check_spot(which, verdicts=[])
    kinds = {d.kind for d in rep.divergences}
    assert not rep.exact and kinds == {"guard_spot_strike_without_verdict"}, sorted(kinds)
    assert sum(1 for d in rep.divergences if d.kind == "guard_spot_strike_without_verdict") == 6


def _resigned(scene, fid: int, version: int, stats: dict):
    records = {f: list(recs) for f, recs in scene.records.items()}
    proofs = dict(scene.proofs)
    i = next(k for k, rec in enumerate(records[fid]) if int(rec.version) == version)
    records[fid][i] = dc_replace(records[fid][i], stats=stats)
    proofs[f"{fid}:{version}"] = json.loads(scene.signer.record_proof_metadata(th.check_record(records[fid][i]))[0][1])
    return records, proofs


@BOTH
def test_a_home_that_strikes_an_honest_learner_is_caught(scene, which):
    """A compromised home signs a record naming a strike against learner 1003, citing a real verdict of that
    learner (a MATCH), then one it invented."""
    fid, ver = next((f, int(r.version)) for f in scene.fids for r in scene.records[f] if any(k.startswith(RL.STAT_SPOT) for k in r.stats))
    rec = next(r for r in scene.records[fid] if int(r.version) == ver)
    good = next(v for v in scene.verdicts() if v["node_id"] == 1003 and v["result"] == "match")
    records, proofs = _resigned(scene, fid, ver, {**dict(rec.stats), RL.spot_stat_key(1003, verdict_id(good)): 2.0})
    rep, _ = scene.check_spot(which, records=records, proofs=proofs)
    assert "guard_spot_verdict_not_a_mismatch_of_this_node" in {d.kind for d in rep.divergences if int(d.node_id or 0) == 1003}
    records, proofs = _resigned(scene, fid, ver, {**dict(rec.stats), RL.spot_stat_key(1003, "0123456789abcdef"): 2.0})
    rep, _ = scene.check_spot(which, records=records, proofs=proofs)
    assert "guard_spot_strike_without_verdict" in {d.kind for d in rep.divergences if int(d.node_id or 0) == 1003}


@BOTH
def test_a_home_that_spares_the_cheat_is_caught(scene, which):
    """The record that named the verdicts, signed again without them: the chain then holds no strike, so
    the quarantine refusals of the later rounds are refusals the sealed rule does not give."""
    fid, ver = next((f, int(r.version)) for f in scene.fids for r in scene.records[f] if any(k.startswith(RL.STAT_SPOT) for k in r.stats))
    rec = next(r for r in scene.records[fid] if int(r.version) == ver)
    records, proofs = _resigned(scene, fid, ver, {k: v for k, v in rec.stats.items() if not k.startswith(RL.STAT_SPOT)})
    rep, _ = scene.check_spot(which, records=records, proofs=proofs)
    assert not rep.exact
    assert any(int(d.node_id or 0) == CHEAT and int(d.version) > ver for d in rep.divergences), sorted({d.kind for d in rep.divergences})
    # and the checker reports the mismatch verdicts no record names
    assert len(rep.to_dict()["unverified_refusals"]["spot_validation"]["mismatch_verdicts_no_record_names"]) == 6
