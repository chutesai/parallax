"""The simulator's independent oracle against the REAL sealed update guards.

One side of every test is the guards' own code as the trunk home runs it: `SyncerEngine.compute`
with a `TrunkUpdateGuard` built from the sealed `public_v1` block (which calls
`prepare_class_merge` inside the canonical merge and `publish_router_mean` for router
snapshots), then `record_commit`. The other side is the oracle's own model of those transforms,
which shares no code with them. The two must agree exactly: same weights, same clip scales, same
published digests.

The record rows are assembled here the way `mesh/runtime/trunk_syncer/syncer.py` assembles them
(post-guard weight and lane norms from the merge rows, `guard_weight` / `guard_clip_scale` per
class); that assembly is the only part of the home this file re-creates.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
import pytest
from nacl.signing import SigningKey

from mesh.control.trunk_authority import lambda_profile_policy
from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.participant.backends.synthetic import independent_oracle as oracle_mod
from mesh.participant.backends.synthetic.independent_oracle import verify_fleet_independent
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.trunk_syncer.admission import Cohort, contributor_weight
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerEngine, apply_candidate
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, REDUCTION, Contributor, VersionRecord, cid_of, rejected
from ops.a1 import genesis_manifest as gm

RUN_ID = "test-oracle-guards-run"
TOKENS = 24 * 4096  # 98304: the weight of every honest window in the simulator


def _oracle_accepts_guards() -> bool:
    return "update_guards" in inspect.signature(verify_fleet_independent).parameters


def _verify(data: dict, **kw):
    """Run the oracle on a guarded run. On code that does not know the sealed block the oracle is
    called the old way, which is how the failing-first run shows the defect."""
    extra = {"update_guards": data["update_guards"]} if _oracle_accepts_guards() else {}
    return verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
        **extra,
        **kw,
    )


def _build_guarded_run(
    tmp_path: Path,
    *,
    n_rounds: int = 3,
    node_ids: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005, 1006),
    policy_overrides: dict | None = None,
    join_round: dict[int, int] | None = None,
    tokens_of: dict[int, int] | None = None,
    guards: bool = True,
    n_fragments: int = 4,
    mutate=None,
    drop_as_norm_outlier: tuple[int, int, int] | None = None,
    content_key_of: dict[int, str] | None = None,
    bias_of: dict[int, float] | None = None,
):
    """Real engine, real guards, `n_rounds` committed rounds on every fragment.

    `join_round`: identity -> the first round it contributes in (default 1), so one cohort holds
    identities at different positions of the new-identity ramp, all of it earned in the chain.
    `mutate(fid, version, rows)` may alter the committed rows (a dishonest home).
    """
    home_sk = SigningKey.generate()
    home_pub = bytes(home_sk.verify_key)
    signer = HomeTrunkAuth(run_id=RUN_ID, holder_id=100, seed=bytes(home_sk), pubkey=home_pub)
    genesis_dir = tmp_path / "genesis"
    write_synthetic_genesis(
        genesis_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=RUN_ID, run_epoch=0,
        n_fragments=n_fragments, H=24, router_family=True, seed=42,
    )
    layouts, _digests, _man = load_layouts_from_genesis(genesis_dir)
    manifest = gm.load_manifest(genesis_dir)
    digests_map = gm.manifest_digests(manifest)
    views_map = {int(fid): gm.class_views_of(manifest, int(fid)) for fid in digests_map}
    lth = lambda_profile_policy(
        run_id=RUN_ID, relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
        home_pubkeys={"100": home_pub.hex()}, router_family=True, run_epoch=0,
    )
    cfg = SyncerConfig(
        memory_mode=str(lth["memory"]), outer_lr=float(lth["outer_lr"]),
        density_schedule=str(lth["density_schedule"]), sensitive_density=float(lth["sensitive_density"]),
        debt_lane=bool(lth["debt_lane"]), debt_density_ratio=float(lth["debt_density_ratio"]),
        rda_amp=str(lth["rda_amp"]), rda_cap_ref=str(lth["rda_cap_ref"]), min_cohort=int(lth["min_cohort"]),
        radial_target=str(lth["radial_target"]), weight_quality_exp=float(lth["weight_quality_exp"]),
        r0_track_alpha=float(lth["r0_track_alpha"]), publication_residual=bool(lth["publication_residual"]),
        H=int(lth["H"]),
    )
    bounds = gm.load_bounds(None)
    sealed_guards = public_v1_policy(**(policy_overrides or {})) if guards else None
    guard = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(sealed_guards)) if guards else None
    engine = SyncerEngine(cfg=cfg, bounds=bounds, update_guards=guard)
    w_full = float(contributor_weight(TOKENS, 24, 1.0, quality_exp=cfg.weight_quality_exp)) * 2.0

    records: dict[int, list[VersionRecord]] = {}
    proofs: dict[str, dict] = {}
    submissions: list[dict] = []
    seen_rows: list[dict] = []
    reclosed: list[tuple[int, int]] = []
    states = {}
    for fid in sorted(layouts):
        pub = gm.load_pub(manifest, fid, verify=True)
        glay = gm.layout_of(manifest, fid)
        states[fid] = FragmentSyncState.genesis(
            fid, pub, classes=glay.classes, digest=digests_map[fid], views=views_map.get(fid),
        )
        records[fid] = []

    # Rounds go fragment by fragment inside a version, as one home serving all of them commits.
    for r in range(1, n_rounds + 1):
        for fid in sorted(layouts):
            lay = layouts[fid]
            st = states[fid]
            envs, pkts, weights, built_of = [], {}, {}, {}
            for nid in node_ids:
                if r < int((join_round or {}).get(nid, 1)):
                    continue
                toks = int((tokens_of or {}).get(nid, TOKENS))
                built = build_trunk_offer(
                    seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24 + fid,
                    layout=lay, run_epoch=0, term=1, version=st.version, base_digest=st.digest,
                    steps_in_window=24, tokens_in_window=toks, density=0.125,
                    debt_density_ratio=0.25 if not lay.is_router_fragment else 0.0, step_s=0.25,
                    density_epoch=0, nominal_tokens_per_step=toks // 24, nominal_sequence=1, is_owner=False,
                    **({"content_key": f"{content_key_of[nid]}-r{r}"} if nid in (content_key_of or {}) else {}),
                    **({"objective_bias": float(bias_of[nid])} if nid in (bias_of or {}) else {}),
                )
                submissions.append(built.metadata)
                envs.append(built.envelope)
                built_of[built.envelope.offer_id] = built
                for lp in built.envelope.lanes:
                    pkts[(built.envelope.offer_id, lp.cls)] = (
                        built.packets.get((lp.cls, "fresh"), b""), built.packets.get((lp.cls, "debt"), b""),
                    )
                weights[built.envelope.offer_id] = (
                    1.0 if lay.is_router_fragment
                    else contributor_weight(toks, 24, 1.0, quality_exp=cfg.weight_quality_exp)
                )
            # Close the round as the home does (syncer.py): rows of each class merge; an offer the
            # guards dropped in one class but folded in another closes the round again without it
            # (at most twice), otherwise the candidate stands and the offer is recorded as rejected.
            dropped: dict[str, str] = {}
            live_envs = list(envs)
            if drop_as_norm_outlier is not None and (fid, r) == tuple(drop_as_norm_outlier[:2]):
                # A dishonest home: leaves one honest offer out and records it as refused for its norm.
                for e in envs:
                    if int(e.node_id) == int(drop_as_norm_outlier[2]):
                        dropped[str(e.offer_id)] = "guard_norm_outlier"
                live_envs = [e for e in envs if str(e.offer_id) not in dropped]
            for attempt in range(3):
                cohort = Cohort(
                    fragment_id=fid, version=st.version, envelopes=tuple(live_envs),
                    packets={k: v for k, v in pkts.items() if k[0] not in dropped},
                    weights={k: v for k, v in weights.items() if k not in dropped}, owners=1,
                )
                cand = engine.compute(st, cohort, version=r, views=views_map.get(fid), w_full=w_full, cfg=cfg, bounds=bounds)
                assert cand.halt is None, f"unexpected halt {cand.halt}"
                kept_rows: dict[str, dict[str, dict]] = {}
                now_dropped: dict[str, str] = {}
                if lay.is_router_fragment:
                    if guard is not None:
                        now_dropped = dict(guard.pop_router_drops(fid, r))
                else:
                    for c_name, mres in cand.merges.items():
                        kept_rows[c_name] = {}
                        for row in (getattr(mres, "rows", ()) or ()):
                            why = str(row.get("dropped", "") or "")
                            if why.startswith("guard_"):
                                now_dropped.setdefault(str(row["offer_id"]), why.split(":", 1)[0])
                            elif not why:
                                kept_rows[c_name][str(row["offer_id"])] = row
                dropped.update(now_dropped)
                dirty = any(oid in kept_rows.get(c, {}) for oid in now_dropped for c in kept_rows)
                if not (dirty and attempt < 2):
                    break
                live_envs = [e for e in live_envs if str(e.offer_id) not in dropped]
                reclosed.append((fid, r))
            rows = []
            for env in sorted(envs, key=lambda e: int(e.node_id)):
                oid = str(env.offer_id)
                if oid in dropped:
                    rows.append(Contributor(
                        node_id=env.node_id, incarnation=1, offer_id=oid, c_tokens=env.c_tokens, c_steps=env.c_steps,
                        weight=0.0, per_class={lp.cls: {"g_norm": lp.g_norm, "e_norm": lp.e_norm, "n_used": 0.0, "s_debt": 0.0} for lp in env.lanes},
                        disposition=rejected(dropped[oid]), step_s=0.25, density=0.125,
                    ))
                    continue
                rda_row = kept_rows.get("rda", {}).get(oid)
                any_row = rda_row or next((kept_rows[c][oid] for c in sorted(kept_rows) if oid in kept_rows[c]), None)
                new_w = float(any_row["weight"]) if (any_row is not None and "weight" in any_row) else float(weights[oid])
                per_class = {}
                for lp in env.lanes:
                    cr = kept_rows.get(lp.cls, {}).get(oid)
                    entry = {
                        "g_norm": float(cr.get("g_norm", lp.g_norm)) if cr else lp.g_norm,
                        "e_norm": float(cr.get("e_norm", lp.e_norm)) if cr else lp.e_norm,
                        "n_used": float(cr.get("n_used", 0.0)) if cr else lp.g_norm, "s_debt": 1.0,
                    }
                    if cr is not None and "guard_clip_scale" in cr and float(cr["guard_clip_scale"]) < 1.0 - 1e-9:
                        entry["guard_clip_scale"] = float(cr["guard_clip_scale"])
                    if cr is not None and "weight" in cr and abs(float(cr["weight"]) - new_w) > 1e-12:
                        entry["guard_weight"] = float(cr["weight"])
                    per_class[lp.cls] = entry
                rows.append(Contributor(
                    node_id=env.node_id, incarnation=1, offer_id=oid, c_tokens=env.c_tokens, c_steps=env.c_steps,
                    weight=new_w, per_class=per_class, disposition=ACCEPTED, step_s=0.25, density=0.125,
                ))
                seen_rows.append({"fid": fid, "version": r, "node_id": int(env.node_id), "weight": new_w, "per_class": per_class,
                                  "raw_g": {lp.cls: float(lp.g_norm) for lp in env.lanes},
                                  "sent": {c: float(kept_rows[c][oid]["sent_norm"]) for c in kept_rows if oid in kept_rows[c]}})
            if mutate is not None:
                rows = mutate(fid, r, rows)
            rec = VersionRecord(
                run_epoch=0, term=1, fragment_id=fid, version=r, kind=KIND_UPDATE, reason="",
                prev_digest=st.digest, digest=str(cand.publication.digest), blob_cid=cid_of(bytes(cand.publication.blob)),
                contributors=tuple(rows), stats={"w_full": w_full, "cohort.min_eff": float(cfg.min_cohort)},
                reduction=REDUCTION, code_version="test-v1", env_digest="0" * 64,
            )
            proofs[f"{fid}:{r}"] = json.loads(signer.record_proof_metadata({
                "run_epoch": 0, "fragment_id": fid, "version": r, "prev_digest": rec.prev_digest,
                "digest": rec.digest, "blob_cid": rec.blob_cid, "kind": rec.kind,
            })[0][1])
            records[fid].append(rec)
            apply_candidate(st, rec, cand)
            if guard is not None:
                guard.record_commit(fid, rec)
    return {
        "genesis_dir": genesis_dir, "sealed_policy": lth, "update_guards": sealed_guards,
        "records_by_fragment": records, "record_proofs": proofs, "submissions": submissions,
        "owner_node_ids": [], "rows": seen_rows, "guard": guard, "layouts": layouts, "reclosed": reclosed,
    }


def _weights(data, fid, version):
    return {r["node_id"]: r["weight"] for r in data["rows"] if r["fid"] == fid and r["version"] == version}


# --------------------------------------------------------------------------------------------
# The defect: a guarded run judged by an oracle that does not know the guards
# --------------------------------------------------------------------------------------------

def test_guarded_run_is_exact_and_reproduces_the_98304_weight(tmp_path: Path):
    """The settling runs' first divergence was `contributor_weight_mismatch`, expected 98304.000000,
    actual 18677.760000: a new identity in its second accepted round weighs 0.19 of its tokens."""
    data = _build_guarded_run(tmp_path, n_rounds=3)
    # The real guards did produce that number: round 2 of a new identity, 98304 * (0.10 + 0.90 * 1/10).
    assert _weights(data, 0, 2)[1001] == pytest.approx(18677.76, abs=1e-6)
    assert _weights(data, 0, 1)[1001] == pytest.approx(9830.4, abs=1e-6)
    rep = _verify(data)
    assert rep.exact, f"guarded run not exact: {rep.first_divergence}"
    assert rep.replay_verified_fragments == 4
    assert rep.updates_checked == 12


def test_guards_absent_is_unchanged(tmp_path: Path):
    """No sealed block: same call, same answer as before, and passing `None` changes nothing."""
    data = _build_guarded_run(tmp_path, n_rounds=2, guards=False)
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4
    old_way = verify_fleet_independent(
        genesis_dir=data["genesis_dir"], sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"], record_proofs=data["record_proofs"],
        submissions=data["submissions"], owner_node_ids=[], require_home_proofs=True, seed=42,
    )
    assert json.dumps(old_way.to_dict(), sort_keys=True) == json.dumps(rep.to_dict(), sort_keys=True)


# --------------------------------------------------------------------------------------------
# Each transform, real guards against the oracle's model
# --------------------------------------------------------------------------------------------

def test_reweighted_by_the_ramp_at_mixed_positions(tmp_path: Path):
    """Identities that joined in different rounds sit at different ramp positions in one cohort."""
    data = _build_guarded_run(tmp_path, n_rounds=8, join_round={1005: 5, 1006: 8})
    w = _weights(data, 0, 8)
    assert w[1001] == pytest.approx(TOKENS * 0.73)   # seven earlier accepted rounds
    assert w[1005] == pytest.approx(TOKENS * 0.37)   # three
    assert w[1006] == pytest.approx(TOKENS * 0.10)   # none
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def test_capped_per_identity_share(tmp_path: Path):
    """Two established identities and four that join in round 11: each established one would hold
    0.42 of the cohort weight and is held to a quarter."""
    data = _build_guarded_run(tmp_path, n_rounds=12, join_round={1003: 11, 1004: 11, 1005: 11, 1006: 11})
    w = _weights(data, 0, 11)
    total = sum(w.values())
    assert w[1003] == pytest.approx(TOKENS * 0.10)
    assert w[1001] / total == pytest.approx(0.25, abs=1e-9), "per-identity share cap did not apply"
    assert w[1001] == pytest.approx(TOKENS * 0.20), "an established identity was not capped"
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def test_capped_young_cohort_share(tmp_path: Path):
    """Five established identities and three newer ones at ramp positions 8, 9 and 6: the newer
    ones together would hold 0.32 of the cohort weight and are held to a fifth."""
    ids = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)
    data = _build_guarded_run(tmp_path, n_rounds=12, node_ids=ids, join_round={1006: 3, 1007: 2, 1008: 5})
    w = _weights(data, 0, 11)
    total = sum(w.values())
    assert (w[1006] + w[1007] + w[1008]) / total == pytest.approx(0.20, abs=1e-9)
    assert w[1001] == pytest.approx(TOKENS)
    assert w[1006] < TOKENS * 0.82 * (1 - 1e-6)
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def _sent_norms(data, cls):
    """What the guards' norm screen sees for each offer of fragment 0, round 1 (the merge's own row)."""
    return sorted(r["sent"][cls] for r in data["rows"] if r["fid"] == 0 and r["version"] == 1 and cls in r["sent"])


def _clip_priors(tmp_path: Path) -> dict:
    """Sealed priors that put the largest honest norm just under the refusal bound (10 priors), so
    offers above 3 priors are clipped and none is refused. The synthetic norms (about 0.0008 on
    rda) are below the default norm floor of 0.001, under which nothing is ever clipped, so the
    floor is sealed at its minimum too."""
    probe = _build_guarded_run(tmp_path / "probe", n_rounds=1)
    out = {"norm_floor_ppm": 1}
    for cls in ("rda", "avg"):
        norms = _sent_norms(probe, cls)
        assert norms and norms[0] > 0.0
        out[f"norm_prior_{cls}_ppm"] = max(1, int(norms[-1] / 9.5 * 1e6))
    return out


def test_clipped_offers(tmp_path: Path):
    """Honest norms between the clip bound and the refusal bound: offers are clipped on both
    classes, in three successive rounds (the bound moves after each), and the oracle agrees."""
    data = _build_guarded_run(tmp_path / "run", n_rounds=3, policy_overrides=_clip_priors(tmp_path))
    clipped_rda = [r for r in data["rows"] if "rda" in r["per_class"] and r["per_class"]["rda"]["g_norm"] < r["raw_g"]["rda"] * (1 - 1e-9)]
    clipped_avg = [r for r in data["rows"] if "guard_clip_scale" in r["per_class"].get("avg", {})]
    assert clipped_rda, "the real guards clipped nothing on the rda class"
    assert clipped_avg, "the real guards clipped nothing on the avg class"
    assert {r["version"] for r in clipped_rda} == {1, 2, 3}
    # The priors come from fragment 0, round 1; elsewhere a few honest norms are above the refusal
    # bound, so the real guards also REFUSED offers here, and the home closed those rounds again.
    refused = [
        (fid, rec.version, c.offer_id) for fid, recs in data["records_by_fragment"].items() for rec in recs
        for c in rec.contributors if str(c.disposition) == "rejected:guard_norm_outlier"
    ]
    assert refused, "the real guards refused nothing"
    assert data["reclosed"], "no round was closed again after a refusal"
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def test_oracle_catches_honest_work_refused_for_its_norm(tmp_path: Path):
    """A home that records an offer as refused for its norm when the sealed bound keeps it. The
    round is closed without the offer, so every digest is consistent: only the bound gives it away."""
    data = _build_guarded_run(tmp_path, n_rounds=2, drop_as_norm_outlier=(0, 2, 1003))
    assert any(
        str(c.disposition) == "rejected:guard_norm_outlier" for c in data["records_by_fragment"][0][1].contributors
    )
    rep = _verify(data)
    assert not rep.exact
    assert "guard_unexpected_reject" in {d.kind for d in rep.divergences}


def test_rejected_offer_and_fleet_shift(tmp_path: Path):
    """A sealed prior so low that every honest norm is above the refusal bound: forty times under
    the fleet's norm. A whole cohort moving at once is a change of regime only up to the sealed
    prior times the sealed drift (four colluders just under the hard norm ceiling could otherwise
    replace the sealed prior for the rest of the stage), so here the cohort stays refused and the
    prior stays what was sealed; the oracle must follow the same rule or it would call the
    offers accepted. (Before the ceiling this test pinned the opposite: the shift to forty
    priors was taken. A shift inside the ceiling is covered by
    tests/guards/test_m1_fleet_shift_keeps_the_sealed_prior.py and by the many-round
    comparison below.)"""
    from mesh.participant.backends.synthetic.independent_oracle import IndependentGuardPolicy, _GuardNormBaseline

    probe = _build_guarded_run(tmp_path / "probe", n_rounds=1)
    norms = _sent_norms(probe, "rda")
    prior_ppm = max(1, int(norms[0] / 40.0 * 1e6))
    sealed = public_v1_policy(norm_prior_rda_ppm=prior_ppm, norm_floor_ppm=1)
    real = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(sealed))
    gp = IndependentGuardPolicy.from_sealed(sealed)
    key = ("trunk", 0, "rda")
    base = _GuardNormBaseline(gp, gp.norm_prior("rda"))
    cohort = {f"o{i}": float(v) for i, v in enumerate(norms)}
    assert len(cohort) >= 4
    cap = (prior_ppm / 1e6) * real.policy.norm_prior_max_drift
    for round_id in (1, 2, 3):
        got = real.norm_tracker.screen_cohort(key, cohort, round_id=round_id)
        mine, shifted = base.screen(list(cohort.values()))
        assert not any(v.ok for v in got.values()), "a cohort at forty sealed priors was accepted"
        assert not any(v.details.get("fleet_shift_detected") for v in got.values())
        assert shifted == 0.0 and not any(ok for ok, _s in mine), "the oracle took a shift the guards refuse"
        base.commit([], shifted)
        snap = real.norm_tracker.snapshot(key)
        warmed, med, mad = base.snapshot()
        assert snap.median <= cap + 1e-12
        assert (snap.warmed_up, snap.median, snap.mad) == (warmed, pytest.approx(med, rel=1e-12), pytest.approx(mad, rel=1e-12))
    assert not real.norm_tracker._stage_anchor.get(key), "a shift to forty sealed priors was committed"


def test_norm_baseline_clip_refuse_and_shift_match_the_guards_over_many_rounds():
    """The running norm bound, against the guards' own tracker, over 39 rounds of cohorts of 1 to 8
    offers with norms from 0.05 to 30: the same offers kept, clipped by the same scale and refused,
    the same fleet-wide shifts detected, and the same baseline left behind after every round."""
    from mesh.participant.backends.synthetic.independent_oracle import IndependentGuardPolicy, _GuardNormBaseline

    gp = IndependentGuardPolicy.from_sealed(public_v1_policy())
    real = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(public_v1_policy()))
    key = ("trunk", 0, "rda")
    base = _GuardNormBaseline(gp, gp.norm_prior("rda"))
    rng = np.random.default_rng(7)
    seen = {"refused": 0, "clipped": 0, "shifts": 0}
    for round_id in range(1, 40):
        norms = {f"o{i}": float(v) for i, v in enumerate(rng.uniform(0.05, 30.0, size=int(rng.integers(1, 9))))}
        got = real.norm_tracker.screen_cohort(key, norms, round_id=round_id)
        mine, shifted = base.screen(list(norms.values()))
        real_shift = 0.0
        seen["refused"] += sum(1 for ok, _s in mine if not ok)
        seen["clipped"] += sum(1 for ok, sc in mine if ok and sc < 1.0)
        seen["shifts"] += 1 if shifted else 0
        for (oid, _v), (ok, scale) in zip(norms.items(), mine):
            assert got[oid].ok == ok, (round_id, oid, norms[oid])
            if ok:
                assert got[oid].norm_clip_scale == pytest.approx(scale, rel=1e-12, abs=0.0)
            if got[oid].details.get("fleet_shift_detected"):
                real_shift = float(got[oid].details["shifted_median"])
        assert real_shift == pytest.approx(shifted, rel=1e-12, abs=0.0)
        accepted = [norms[oid] * got[oid].norm_clip_scale for oid in norms if got[oid].ok]
        if real_shift:
            real.norm_tracker.apply_fleet_shift(key, real_shift, round_id=round_id)
        if accepted:
            real.norm_tracker.observe_round(key, accepted, round_id=round_id)
        base.commit(accepted, shifted)
        snap = real.norm_tracker.snapshot(key)
        warmed, med, mad = base.snapshot()
        assert (snap.warmed_up, snap.median, snap.mad) == (warmed, pytest.approx(med, rel=1e-12), pytest.approx(mad, rel=1e-12))
    assert seen["refused"] > 0 and seen["clipped"] > 0, seen


def test_direction_and_caps_match_the_guards_on_random_cohorts():
    """The pure pieces, against the guards' own functions, on cohorts built to exercise them."""
    from mesh.guards.direction import _sketch_sparse_offer, screen_precomputed_direction
    from mesh.guards.intake import cap_cohort_weight_shares, cap_young_cohort_weight_share
    from mesh.participant.backends.synthetic.independent_oracle import (
        IndependentGuardPolicy, _guard_cap_shares, _guard_cap_young, _guard_direction_scales, _guard_sketch,
    )

    sealed = public_v1_policy()
    gp = IndependentGuardPolicy.from_sealed(sealed)
    real_pol = UpdateGuardsPolicy.from_sealed(sealed)
    for name in (
        "norm_floor", "norm_prior_rda", "norm_prior_avg", "norm_prior_router", "norm_prior_max_drift",
        "norm_max_step_ratio", "norm_reject_mad_mult", "norm_hard_mult", "norm_clip_mult", "max_elem_abs",
        "max_g_norm", "max_e_norm_ratio", "direction_min_weight_scale", "direction_min_coherence",
        "direction_min_cosine", "direction_min_sign_agree", "direction_mac_numeric_tol", "max_weight_share",
        "young_initial_weight", "young_cohort_max_share", "young_ramp_rounds", "norm_warmup_rounds", "norm_mad_window",
    ):
        assert getattr(gp, name) == getattr(real_pol, name), name
    rng = np.random.default_rng(11)
    # Sketch: both the exact (small) and the folded (large) case.
    for numel in (4096, 16384):
        pos = np.sort(rng.choice(numel, size=numel // 8, replace=False)).astype(np.int64)
        vals = rng.standard_normal(pos.size).astype(np.float32)
        dim = min(numel, 8192)
        assert np.array_equal(_guard_sketch(pos, vals, numel, dim), _sketch_sparse_offer(pos, vals, numel=numel, dim=dim))
    # Direction: a coherent cohort with offers pointing away from it, of several sizes.
    saw_downweight = False
    for trial in range(40):
        k = int(rng.integers(3, 14))
        centre = rng.standard_normal(512).astype(np.float32)
        mat = np.stack([centre + rng.standard_normal(512).astype(np.float32) * float(rng.uniform(0.2, 3.0)) for _ in range(k)])
        for j in range(int(rng.integers(0, max(1, k // 3)))):
            mat[j] = -mat[j] * float(rng.uniform(0.5, 2.0))
        if trial % 7 == 0:
            mat[-1] = 0.0
        keys = [f"o{i}" for i in range(k)]
        got, _stats = screen_precomputed_direction(keys, mat, real_pol)
        mine = _guard_direction_scales(mat, gp)
        for key_, m in zip(keys, mine):
            assert got[key_].ok == (m is not None)
            if m is not None:
                assert float(got[key_].weight_scale) == pytest.approx(m, rel=1e-12, abs=0.0)
                saw_downweight = saw_downweight or m < 1.0
    assert saw_downweight, "no cohort exercised the soft direction weight"
    # Caps.
    for _ in range(300):
        k = int(rng.integers(1, 12))
        w = {f"o{i}": float(rng.uniform(0.0, 5.0) ** 3) for i in range(k)}
        young = {key_ for key_ in w if rng.uniform() < 0.5}
        a = cap_young_cohort_weight_share(w, young_keys=young, max_young_share=real_pol.young_cohort_max_share)
        b = _guard_cap_young(w, young, gp.young_cohort_max_share)
        assert a.keys() == b.keys() and all(a[x] == pytest.approx(b[x], rel=1e-12, abs=0.0) for x in a)
        c = cap_cohort_weight_shares(a, max_share=real_pol.max_weight_share)
        d = _guard_cap_shares(b, gp.max_weight_share)
        assert c.keys() == d.keys() and all(c[x] == pytest.approx(d[x], rel=1e-12, abs=0.0) for x in c)


# --------------------------------------------------------------------------------------------
# The oracle still catches a home that departs from the sealed guards
# --------------------------------------------------------------------------------------------

def _bump_weight(factor):
    def mutate(fid, version, rows):
        if fid != 0 or version != 2:
            return rows
        out = list(rows)
        out[0] = dc_replace(out[0], weight=float(out[0].weight) * factor)
        return out
    return mutate


def test_oracle_catches_a_weight_the_sealed_ramp_cannot_give(tmp_path: Path):
    """A home that records 0.25 of the tokens for a new identity (the ramp gives 0.10, 0.19, 0.28...)."""
    data = _build_guarded_run(tmp_path, n_rounds=2, mutate=_bump_weight(0.25 / 0.19))
    rep = _verify(data)
    assert not rep.exact
    assert "guard_weight_unexplained" in {d.kind for d in rep.divergences}


def test_oracle_catches_a_ramp_position_the_chain_cannot_support(tmp_path: Path):
    """A home that gives a new identity the weight of one with five accepted rounds (0.55) in its
    second round: a valid ramp value, but the chain holds only one earlier accepted round."""
    data = _build_guarded_run(tmp_path, n_rounds=2, mutate=_bump_weight(0.55 / 0.19))
    rep = _verify(data)
    assert not rep.exact
    kinds = {d.kind for d in rep.divergences}
    assert "guard_weight_unexplained" in kinds


def test_oracle_catches_a_weight_above_the_unguarded_weight(tmp_path: Path):
    data = _build_guarded_run(tmp_path, n_rounds=2, mutate=_bump_weight(1.0 / 0.19 * 1.5))
    rep = _verify(data)
    assert not rep.exact
    assert "contributor_weight_mismatch" in {d.kind for d in rep.divergences}


def test_oracle_catches_a_skipped_clip(tmp_path: Path):
    """A home that records an offer unclipped where the sealed bound clips it."""
    priors = _clip_priors(tmp_path)

    def mutate(fid, version, rows):
        if fid != 0 or version != 1:
            return rows
        out = list(rows)
        pc = {c: dict(v) for c, v in out[0].per_class.items()}
        victim = max(range(len(out)), key=lambda i: float(out[i].per_class["rda"]["n_used"]))
        pc = {c: dict(v) for c, v in out[victim].per_class.items()}
        pc["rda"]["g_norm"] = float(pc["rda"]["g_norm"]) * 1.5
        out[victim] = dc_replace(out[victim], per_class=pc)
        return out

    data = _build_guarded_run(tmp_path / "run", n_rounds=1, policy_overrides=priors, mutate=mutate)
    rep = _verify(data)
    assert not rep.exact
    assert "guard_clip_mismatch" in {d.kind for d in rep.divergences}


def test_profile_keys_the_oracle_does_not_model_are_reported_not_passed(tmp_path: Path):
    from mesh.participant.backends.synthetic.independent_oracle import IndependentGuardPolicy

    gp = IndependentGuardPolicy.from_sealed(public_v1_policy())
    assert gp.not_modelled == ()
    assert IndependentGuardPolicy.from_sealed(None) is None
    # The trunk mode trimmed_mean, which this test used as its key the check does not model, can no longer
    # be sealed (a home must always be movable; update_guards.validate_policy refuses it, and so does the
    # check's own reader of the sealed policy). A stage boundary list is another key the check does not model.
    import pytest
    from mesh.wire.status import DynError

    with pytest.raises(DynError, match="movable"):
        public_v1_policy(aggregation_mode="trimmed_mean")
    with pytest.raises(DynError, match="movable"):
        IndependentGuardPolicy.from_sealed(dict(public_v1_policy(), aggregation_mode="trimmed_mean"))
    gp2 = IndependentGuardPolicy.from_sealed(public_v1_policy(norm_stage_boundaries=[1000]))
    assert gp2.not_modelled
    data = _build_guarded_run(tmp_path, n_rounds=1)
    data["update_guards"] = public_v1_policy(norm_stage_boundaries=[1000])
    rep = _verify(data)
    assert not rep.exact
    assert "guard_not_modelled" in {d.kind for d in rep.divergences}
    assert hasattr(oracle_mod, "_guard_router_mean")


# --------------------------------------------------------------------------------------------
# The duplicate screen
# --------------------------------------------------------------------------------------------

def test_near_duplicate_cluster_of_four_reproduces_the_0475_factor(tmp_path: Path):
    """The settling run af10fd103_m1_n256 recorded four new identities at 0.0475 of their tokens:
    0.19 (second accepted round) times 0.25, the weight of each member of a cluster of four offers
    that point the same way. Four identities here send nearly the same values (same window, a
    slightly different bias each), the other four their own."""
    ids = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)
    data = _build_guarded_run(
        tmp_path, n_rounds=2, node_ids=ids,
        content_key_of={1001: "w", 1002: "w", 1003: "w", 1004: "w"},
        bias_of={1001: 0.0005, 1002: 0.001, 1003: 0.0015, 1004: 0.002},
    )
    w = _weights(data, 0, 2)
    assert w[1005] == pytest.approx(TOKENS * 0.19)
    assert w[1001] == pytest.approx(TOKENS * 0.0475), "the real guards did not down-weight the cluster"
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def test_byte_identical_offers_first_keeps_its_weight(tmp_path: Path):
    """Two identities send byte-identical values: the first received keeps its weight, the copy
    is scaled to 0.05. Which one was first is not in the record; the oracle tries both."""
    ids = (1001, 1002, 1003, 1004, 1005, 1006)
    data = _build_guarded_run(tmp_path, n_rounds=2, node_ids=ids, content_key_of={1002: "same", 1005: "same"})
    w = _weights(data, 0, 1)
    assert sorted(round(w[n] / TOKENS, 6) for n in (1002, 1005)) == [0.005, 0.1]
    rep = _verify(data)
    assert rep.exact, rep.first_divergence
    assert rep.replay_verified_fragments == 4


def test_duplicate_screen_matches_the_guards_on_random_cohorts():
    from mesh.guards.dedup import DuplicateDetector, _sparse_content_digest
    from mesh.guards.direction import _sketch_sparse_offer
    from mesh.participant.backends.synthetic.independent_oracle import IndependentGuardPolicy, _guard_duplicate_scales

    sealed = public_v1_policy()
    gp = IndependentGuardPolicy.from_sealed(sealed)
    real_pol = UpdateGuardsPolicy.from_sealed(sealed)
    rng = np.random.default_rng(5)
    saw = 0
    for trial in range(60):
        numel = int(rng.choice([200, 4096, 16384]))
        k = int(rng.integers(2, 12))
        contents = []
        base_pos = np.sort(rng.choice(numel, size=min(numel, 64), replace=False)).astype(np.int64)
        base_vals = rng.standard_normal(base_pos.size).astype(np.float32)
        for i in range(k):
            if rng.uniform() < 0.5:
                contents.append((base_pos, (base_vals * np.float32(rng.uniform(0.5, 2.0)) + rng.standard_normal(base_pos.size).astype(np.float32) * np.float32(0.01)).astype(np.float32)))
            else:
                pos = np.sort(rng.choice(numel, size=min(numel, 64), replace=False)).astype(np.int64)
                contents.append((pos, rng.standard_normal(pos.size).astype(np.float32)))
        dim = min(numel, 256)
        sketches = np.stack([_sketch_sparse_offer(p_, v_, numel=numel, dim=dim) for p_, v_ in contents], axis=0)
        keys = [f"o{i}" for i in range(k)]
        got, _stats, _acc = DuplicateDetector(real_pol).screen_precomputed_round(
            "t", round_id=1, offer_ids=keys, identities=[f"id{i}" for i in range(k)],
            digests=[_sparse_content_digest(p_, v_) for p_, v_ in contents], sketches=sketches, pure=True,
        )
        mine, groups = _guard_duplicate_scales(contents, numel, gp)
        assert groups == []
        for key_, m in zip(keys, mine):
            assert got[key_].ok and float(got[key_].weight_scale) == pytest.approx(m, rel=1e-12, abs=0.0)
            saw += 1 if m < 1.0 else 0
    assert saw > 20
