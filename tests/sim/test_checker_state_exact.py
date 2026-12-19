"""The independent checker must carry the SAME STATE as an honest trunk home, not only reach the same
digests (label lane-check).

The digest of a version covers the published values. A fragment also carries momentum and the publication
residual from one version to the next, and those are in no digest: a checker whose momentum differs from the
home's reproduces the digests for a while (rounding to the published format hides the difference) and then
reports a divergence at a version where nothing went wrong, or never reports and is simply not checking.

The scene that produced it in the guarded kit runs, with the real home and the real guards: one home serves
two fragments. A learner is refused on fragment 1 round after round (its rda norm is far above the sealed
bound) and is honest on fragment 0. Its standing on that home (the reputation ledger: throttle after three
refusals, quarantine after four) changes BETWEEN the moment its fragment 0 offer arrives and the moment
fragment 0's round is merged, because fragment 1's round is committed in between. The home counts the offer
in the cohort evidence behind `mass` at the weight it was admitted with and merges it at the weight its
standing gives at the merge. The record pins both; the checker guessed the first from the second.

After every run here the checker's state (momentum of each class, residual, published values) must equal
the home's bit for bit on both fragments, and its verdict must be exact.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pytest
from nacl.signing import SigningKey

from mesh.control import trunk_authority as TA
from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.participant.backends.synthetic.independent_oracle import verify_fleet_independent
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.canonical_root import Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, syncer_config_from_env
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE
from ops.a1 import genesis_manifest as gm

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "fx-check-state-exact"
TOKENS = 24 * 4096
NODES = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)
OWNER = 1001
X = 1005                                       # refused on fragment 1 every round, honest on fragment 0
LAST = 1008                                    # its fragment 0 offer arrives after fragment 1's round is committed
PRIOR_RDA_PPM, PRIOR_AVG_PPM = 2000, 45000


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DV = _load("det_vectors")
from scripts import trunk_independent_oracle as KIT  # noqa: E402
CHECKERS = {"simulator": verify_fleet_independent, "kit": KIT.verify_fleet_independent}
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])


def _run(tmp_path: Path, *, rounds: int = 8, interleave: bool = True) -> dict:
    home_sk = SigningKey.generate()
    home_pub = bytes(home_sk.verify_key)
    signer = HomeTrunkAuth(run_id=RUN_ID, holder_id=100, seed=bytes(home_sk), pubkey=home_pub)
    genesis_dir = tmp_path / "genesis"
    write_synthetic_genesis(genesis_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=RUN_ID, run_epoch=0,
                            n_fragments=2, H=24, router_family=False, seed=42)
    layouts, _digests, _man = load_layouts_from_genesis(genesis_dir)
    manifest = gm.load_manifest(genesis_dir)
    digests_map = gm.manifest_digests(manifest)
    fids = (0, 1)
    lth = TA.lambda_profile_policy(run_id=RUN_ID, relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
                                   home_pubkeys={"100": home_pub.hex()}, router_family=False, run_epoch=0)
    lth["outer_arithmetic"] = 1                       # what every new run seals
    env = {str(k): str(v) for k, v in successor.pins("home", profile=str(lth.get("successor_profile", "eight-bee-successor-v4"))).items()}
    env.update(TA.sealed_scale_env(lth))
    cfg = syncer_config_from_env(SyncerConfig, env)
    loop = dc_replace(SyncerLoopConfig.from_env(env), fragments=2)
    sealed_guards = public_v1_policy(**{"norm_floor_ppm": 1, "norm_prior_rda_ppm": PRIOR_RDA_PPM, "norm_prior_avg_ppm": PRIOR_AVG_PPM})
    guard = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(sealed_guards))
    views = {f: gm.class_views_of(manifest, f) for f in fids}
    states = {f: FragmentSyncState.genesis(f, gm.load_pub(manifest, f, verify=True), classes=gm.layout_of(manifest, f).classes,
                                           digest=digests_map[f], views=views[f]) for f in fids}
    hub, clk = DV.Hub(), DV.Clock()
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n == OWNER)) for n in NODES}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096, active_for_mass=True) for n in NODES}
    home = TrunkSyncer(transport=hub, states=states, views=views, update_guards=guard, roster=roster,
                       throughput=tp, bounds=gm.load_bounds(None), run_epoch=0, loop_cfg=loop, cfg=cfg, clock=clk,
                       code_version="fx-check")
    home.start(clk())
    records: dict[int, list] = {0: [], 1: []}
    proofs, retained, acked, standing = {}, {}, [], []

    def offer(fid: int, nid: int, r: int):
        st = states[fid]
        built = build_trunk_offer(
            seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=layouts[fid],
            run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
            tokens_in_window=TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
            nominal_tokens_per_step=TOKENS // 24, nominal_sequence=1, is_owner=(nid == OWNER))
        envl = built.envelope
        if fid == 1 and nid == X:
            envl = dc_replace(envl, lanes=tuple(
                dc_replace(lp, g_norm=float(lp.g_norm) * 400.0) if lp.cls == "rda" else lp for lp in envl.lanes))
        hub.submit(envl, dict(built.packets))
        acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
        retained[envl.offer_id] = {
            "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
            "is_owner": nid == OWNER, "grant_ids": (),
            "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                               "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                               "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
        }

    def keep(recs):
        for rec in recs:
            f = int(rec.fragment_id)
            records[f].append(rec)
            proofs[f"{f}:{rec.version}"] = json.loads(signer.record_proof_metadata({
                "run_epoch": 0, "fragment_id": f, "version": int(rec.version), "prev_digest": rec.prev_digest,
                "digest": rec.digest, "blob_cid": rec.blob_cid, "kind": rec.kind,
            })[0][1])

    def until(fid: int, n: int):
        for _ in range(200):
            if len(records[fid]) >= n:
                return
            keep(home.tick(clk.advance(16.0)))
        raise AssertionError(f"fragment {fid} never reached {n} records")

    for r in range(1, rounds + 1):
        late = [LAST] if interleave else []
        for nid in NODES:
            if nid not in late:
                offer(0, nid, r)
        keep(home.tick(clk.advance(0.5)))               # fragment 0 takes in its offers (X's among them) and stays open
        at_arrival = guard.reputation.status(str(X)).action
        assert len(records[0]) == r - 1, "fragment 0 must still be open while fragment 1's round is committed"
        for nid in NODES:
            offer(1, nid, r)
        until(1, r)                                     # fragment 1 commits: X refused there once more
        at_merge = guard.reputation.status(str(X)).action
        for nid in late:
            offer(0, nid, r)
        until(0, r)
        standing.append((r, at_arrival, at_merge))
    return {"genesis_dir": genesis_dir, "lth": lth, "guards": sealed_guards, "records": records, "proofs": proofs,
            "retained": retained, "acked": acked, "states": states, "standing": standing}


def _check(data: dict, which: str):
    state: dict = {}
    rep = CHECKERS[which](
        genesis_dir=data["genesis_dir"], sealed_policy=data["lth"], records_by_fragment=data["records"],
        record_proofs=data["proofs"], owner_node_ids=[OWNER], replay_fragments=[0, 1], require_home_proofs=True,
        seed=42, update_guards=data["guards"], acknowledged_offers=data["acked"], submissions=(),
        retained_offers=data["retained"], state_out=state)
    return rep, state


def _state_differences(data: dict, state: dict) -> list[str]:
    out = []
    for fid, st in data["states"].items():
        mine = state[fid]
        for cls, u in st.u.items():
            if np.asarray(mine["u"][cls], dtype=np.float32).tobytes() != u.detach().cpu().numpy().astype(np.float32).tobytes():
                out.append(f"fragment {fid}: momentum of class {cls}")
        res = st.publication_residual
        if res is not None and np.asarray(mine["residual"], dtype=np.float32).tobytes() != res.detach().cpu().numpy().astype(np.float32).tobytes():
            out.append(f"fragment {fid}: publication residual")
        if mine["digest"] != st.digest:
            out.append(f"fragment {fid}: digest")
    return out


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("scene"))


def test_the_scene_changes_a_learner_s_standing_between_arrival_and_merge(scene):
    recs0 = scene["records"][0]
    assert all(r.kind == KIND_UPDATE for r in recs0)
    assert any(a != m for _r, a, m in scene["standing"]), scene["standing"]
    by_v = {int(r.version): r for r in recs0}
    w0 = float(TOKENS)
    # arrived in good standing, merged throttled: half weight in the merge, the full weight as cohort evidence
    late_throttle = [r for r, a, m in scene["standing"] if (a, m) == ("normal", "throttle")]
    assert late_throttle, scene["standing"]
    for r in late_throttle:
        assert any(int(c.node_id) == X and c.accepted for c in by_v[r].contributors)
        assert (int(by_v[r].stats["avg.merge.n_rda"]), float(by_v[r].stats["avg.merge.sum_w_rda"])) == (8, 8 * w0)
    # arrived throttled, refused for its standing inside the merge: still half a weight of cohort evidence
    late_quarantine = [r for r, a, m in scene["standing"] if (a, m) == ("throttle", "quarantine")]
    assert late_quarantine, scene["standing"]
    for r in late_quarantine:
        assert any(int(c.node_id) == X and str(c.disposition).startswith("rejected:guard_quarantined") for c in by_v[r].contributors)
        assert (int(by_v[r].stats["avg.merge.n_rda"]), float(by_v[r].stats["avg.merge.sum_w_rda"])) == (8, 7.5 * w0)
    # refused on arrival: not in the cohort at all
    early = [r for r, a, m in scene["standing"] if a == "quarantine"]
    assert early, scene["standing"]
    for r in early:
        assert (int(by_v[r].stats["avg.merge.n_rda"]), float(by_v[r].stats["avg.merge.sum_w_rda"])) == (7, 7 * w0)


@BOTH
def test_the_checker_is_exact_and_carries_the_home_s_state(scene, which):
    rep, state = _check(scene, which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.detail[:200]) for d in rep.divergences][:6]
    assert _state_differences(scene, state) == []


@BOTH
def test_cohort_evidence_no_admission_can_give_is_reported(scene, which):
    """A home that pins a cohort weight behind `mass` which no admissible admission of the cohort gives
    (here: 1.5 times one learner's weight more) is reported even though nothing else in the record moved."""
    recs0 = list(scene["records"][0])
    v = 2
    rec = recs0[v - 1]
    stats = dict(rec.stats)
    stats["avg.merge.sum_w_rda"] = float(stats["avg.merge.sum_w_rda"]) + 1.5 * float(TOKENS)
    recs0[v - 1] = dc_replace(rec, stats=stats)
    data = dict(scene, records={0: recs0, 1: scene["records"][1]})
    rep, _state = _check(data, which)
    kinds = {(d.kind, d.fragment_id, d.version) for d in rep.divergences}
    assert ("guard_evidence_unexplained", 0, v) in kinds, kinds
