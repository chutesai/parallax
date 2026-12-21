"""The independent checker against a COMPROMISED trunk home in a guarded run (label an internal lane, finding C2).

A production run seals the update guards, and the guards decide what is merged: who is refused, how far an
offer is clipped, what weight it enters the merge with. A home that is compromised can record decisions the
sealed rules never produce and publish bytes that agree with its own record. The checker therefore must not
read a guard decision from the record: it recomputes every one from the offers with its own arithmetic,
compares, and folds what IT computed.

One side of every test is the real trunk home (`TrunkSyncer`, configured from the sealed policy through the
same environment a home process gets) with the real guards (`TrunkUpdateGuard`) on a transport that only
stores. In the "compromised" cases one function of that home's guards is replaced by one that cheats, so
the home's record and its published bytes agree with each other and disagree with the sealed rules. The
other side is the checker, which shares no code with the guards and is given what a checker has: the
genesis, the sealed blocks, the committed records with their proofs, the offers the relays hold and the
relays' list of acknowledged offers.

Cases: (a) a clip scale the rules do not give, (b) a weight for a contributor the rules refuse, (c) a
contributor left out of the record, (d) a copied offer counted at full weight twice. Each must be caught;
the same scenes run by an honest home must be exact.
"""
from __future__ import annotations

import importlib.util
from dataclasses import replace as dc_replace
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from mesh.control import trunk_authority as TA
from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy
from mesh.guards import GuardVerdict
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.intake import CompletedGrantRecord
from mesh.participant.backends.synthetic.independent_oracle import verify_fleet_independent
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.canonical_root import Member
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, syncer_config_from_env
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE
from ops.a1 import genesis_manifest as gm

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "det2-compromised-home"
TOKENS = 24 * 4096
NODES = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)
OWNER = 1001
PRIOR_RDA_PPM, PRIOR_AVG_PPM = 2000, 45000   # at this toy fleet's own norms (rda about 0.0012, avg about 0.04): no fleet-wide shift is needed to let honest learners in


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DV = _load("det_vectors")
from scripts import trunk_independent_oracle as KIT  # noqa: E402
CHECKERS = {"simulator": verify_fleet_independent, "kit": KIT.verify_fleet_independent}
BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])


def _run(tmp_path: Path, *, rounds: int = 5, cheat=None, norm_gain=None, copy_of=None, hide=None,
         policy_overrides: dict | None = None, grants: bool = False, recite=None) -> dict:
    """`rounds` guarded rounds of one trunk fragment through the real home.

    `norm_gain(round, node)`: a learner that sends its rda lane with that many times the norm.
    `copy_of`: node -> node whose content it copies from round 2 on (byte-identical packets).
    `hide(round, node)`: the home never looks at that acknowledged offer (it is in no record).
    `cheat(guard)`: replaces a function of the home's guards (a compromised home).
    `grants`: grant scope is sealed; every offer cites a grant the data authority completed for its sender
    (the home's guards are fed the authority's records, as a home reads them from the control store).
    `recite(round, node)`: that offer cites the grant its sender's previous offer cited (already consumed)."""
    home_sk = SigningKey.generate()
    home_pub = bytes(home_sk.verify_key)
    signer = HomeTrunkAuth(run_id=RUN_ID, holder_id=100, seed=bytes(home_sk), pubkey=home_pub)
    genesis_dir = tmp_path / "genesis"
    write_synthetic_genesis(genesis_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=RUN_ID, run_epoch=0,
                            n_fragments=2, H=24, router_family=False, seed=42)
    layouts, _digests, _man = load_layouts_from_genesis(genesis_dir)
    manifest = gm.load_manifest(genesis_dir)
    digests_map = gm.manifest_digests(manifest)
    fid = 0
    lay = layouts[fid]
    views = gm.class_views_of(manifest, fid)
    lth = TA.lambda_profile_policy(run_id=RUN_ID, relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
                                   home_pubkeys={"100": home_pub.hex()}, router_family=False, run_epoch=0)
    lth["outer_arithmetic"] = 1                       # what the launch tool seals for every new run
    # the environment a home process is started with: the sealed profile's pins, then the sealed scale keys
    env = {str(k): str(v) for k, v in successor.pins("home", profile=str(lth.get("successor_profile", "eight-bee-successor-v4"))).items()}
    env.update(TA.sealed_scale_env(lth))
    cfg = syncer_config_from_env(SyncerConfig, env)
    loop = dc_replace(SyncerLoopConfig.from_env(env), fragments=1)
    assert int(cfg.outer_arithmetic) == 1
    # The profile's norm priors are upper bounds measured on another shape (1.8 on rda); this toy sends about
    # 0.0035. Sealed here at the toy's scale so the guards act from the first round: above three priors an
    # offer is clipped, far above it is refused.
    sealed_guards = public_v1_policy(**{"norm_floor_ppm": 1, "norm_prior_rda_ppm": PRIOR_RDA_PPM, "norm_prior_avg_ppm": PRIOR_AVG_PPM,
                                        **({"enforce_grant_scope": True, "require_grant_ids": True} if grants else {}),
                                        **(policy_overrides or {})})
    guard = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(sealed_guards))
    grant_records: dict[str, dict] = {}
    last_grant: dict[int, str] = {}
    if grants:
        for nid in NODES:
            guard.grants.register_identity_alias(f"pid-{nid}", str(nid))
    if cheat is not None:
        cheat(guard)
    glay = gm.layout_of(manifest, fid)
    st = FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=glay.classes,
                                   digest=digests_map[fid], views=views)
    hub, clk = DV.Hub(), DV.Clock()
    real_pull = hub.pull_envelopes
    hidden: set[str] = set()
    hub.pull_envelopes = lambda fids, since: [(s, e, p) for s, e, p in real_pull(fids, since) if e.offer_id not in hidden]
    roster = {n: Member(incarnation=1, weight=1.0, owner=(n == OWNER)) for n in NODES}
    tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096, active_for_mass=True) for n in NODES}
    home = TrunkSyncer(transport=hub, states={fid: st}, views={fid: views}, update_guards=guard, roster=roster,
                       throughput=tp, bounds=gm.load_bounds(None), run_epoch=0, loop_cfg=loop, cfg=cfg, clock=clk,
                       code_version="det2")
    home.start(clk())
    records, proofs, retained, acked, submissions = [], {}, {}, [], []
    for r in range(1, rounds + 1):
        for nid in NODES:
            src = (copy_of or {}).get(nid, nid) if r >= 2 else nid
            gid = ""
            if grants:
                if recite is not None and recite(r, nid):
                    gid = last_grant[nid]
                else:
                    gid = f"range-{nid}-{r}"
                    grant_records[gid] = {"participant_id": f"pid-{nid}", "completed": True, "completed_tokens": TOKENS,
                                          "completion_order": 1000 * r + (nid - 1000)}
                    guard.grants.record_grant_record(CompletedGrantRecord(
                        range_id=gid, participant_id=f"pid-{nid}", incarnation=1, token_count=TOKENS,
                        completed_tokens=TOKENS, completed_parts=1, completed=True,
                        completion_order=grant_records[gid]["completion_order"]))
                last_grant[nid] = gid
            built = build_trunk_offer(
                seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=lay,
                run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
                tokens_in_window=TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
                nominal_tokens_per_step=TOKENS // 24, nominal_sequence=1, is_owner=(nid == OWNER),
                **({"content_key": f"shared-{src}-r{r}"} if copy_of else {}),
                **({"grant_ids": (gid,)} if gid else {}),
            )
            envl = built.envelope
            gain = float(norm_gain(r, nid)) if norm_gain is not None else 1.0
            if gain != 1.0:
                envl = dc_replace(envl, lanes=tuple(
                    dc_replace(lp, g_norm=float(lp.g_norm) * gain) if lp.cls == "rda" else lp for lp in envl.lanes))
            if hide is not None and hide(r, nid):
                hidden.add(envl.offer_id)
            hub.submit(envl, dict(built.packets))
            submissions.append(dict(built.metadata))
            acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
            retained[envl.offer_id] = {
                "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
                "is_owner": nid == OWNER, "grant_ids": ((gid,) if gid else ()),
                "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                                   "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                                   "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
            }
        recs = []
        for _ in range(120):                      # a round missing a member closes at its deadline
            recs = home.tick(clk.advance(16.0))
            if recs:
                break
        assert len(recs) == 1, f"round {r}: the home committed {len(recs)} records"
        rec = recs[0]
        records.append(rec)
        proofs[f"{fid}:{rec.version}"] = __import__("json").loads(signer.record_proof_metadata({
            "run_epoch": 0, "fragment_id": fid, "version": int(rec.version), "prev_digest": rec.prev_digest,
            "digest": rec.digest, "blob_cid": rec.blob_cid, "kind": rec.kind,
        })[0][1])
    return {"genesis_dir": genesis_dir, "lth": lth, "guards": sealed_guards, "records": records, "proofs": proofs,
            "retained": retained, "acked": acked, "submissions": submissions, "fid": fid,
            "grant_records": (grant_records if grants else None),
            "grant_identities": ({n: f"pid-{n}" for n in NODES} if grants else None)}


def _check(data: dict, which: str):
    """`which`: "simulator" (mesh/participant/backends/synthetic/independent_oracle.py, used by the
    simulator's runs) or "kit" (scripts/trunk_independent_oracle.py, used by the launch kit's runs)."""
    import inspect
    verify = CHECKERS[which]
    params = inspect.signature(verify).parameters
    common = dict(
        genesis_dir=data["genesis_dir"], sealed_policy=data["lth"], records_by_fragment={data["fid"]: data["records"]},
        record_proofs=data["proofs"], owner_node_ids=[OWNER], replay_fragments=[data["fid"]],
        require_home_proofs=True, seed=42,
    )
    if "update_guards" in params:
        common["update_guards"] = data["guards"]
    if "acknowledged_offers" in params:
        common["acknowledged_offers"] = data["acked"]
    if "retained_offers" not in params:
        # a checker from before this work: it can only rebuild offers from the learners' own log
        return verify(submissions=data["submissions"], **common)
    if data.get("grant_records") is not None and not data.get("withhold_grant_records"):
        common.update(grant_records=data["grant_records"], grant_identities=data["grant_identities"])
    return verify(submissions=(), retained_offers=data["retained"], **common)


def _kinds(rep) -> set[str]:
    return {d.kind for d in rep.divergences}


def _rows(data, pred) -> list:
    return [(int(rec.version), c) for rec in data["records"] for c in rec.contributors if pred(c)]


BIG, HUGE = 1005, 1006
_gain = lambda r, n: {BIG: 6.0, HUGE: 400.0}.get(n, 1.0)      # noqa: E731


@BOTH
def test_honest_home_with_guards_acting_is_exact(tmp_path, which):
    data = _run(tmp_path, norm_gain=_gain)
    assert all(r.kind == KIND_UPDATE for r in data["records"])
    clipped = _rows(data, lambda c: c.accepted and int(c.node_id) == BIG
                    and float(c.per_class["rda"]["g_norm"]) < 0.99 * float(data["retained"][c.offer_id]["lanes"]["rda"]["g_norm"]))
    refused = _rows(data, lambda c: int(c.node_id) == HUGE and str(c.disposition).startswith("rejected:guard_"))
    assert clipped and refused, "the scene must make the sealed guards clip one learner and refuse another"
    rep = _check(data, which)
    assert rep.exact, [d.to_dict() for d in rep.divergences[:4]]
    assert rep.updates_checked == len(data["records"]) and rep.per_fragment[data["fid"]]["replay_ok"]
    assert rep.acknowledged_offers_checked == len(data["acked"])


@BOTH
def test_a_a_clip_scale_the_rules_do_not_give_is_caught(tmp_path, which):
    victim = 1003

    def cheat(guard):
        real = guard.norm_tracker.screen_cohort

        def screen(key, norm_map, **kw):
            out = real(key, norm_map, **kw)
            for oid, v in list(out.items()):
                if f"-n{victim}-" in oid:
                    if v.ok and key[2] == "rda":
                        out[oid] = dc_replace(v, norm_clip_scale=0.5)
            return out
        guard.norm_tracker.screen_cohort = screen

    data = _run(tmp_path, cheat=cheat, norm_gain=_gain)
    cheated = _rows(data, lambda c: c.accepted and int(c.node_id) == victim
                    and float(c.per_class["rda"]["g_norm"]) < 0.6 * float(data["retained"][c.offer_id]["lanes"]["rda"]["g_norm"]))
    assert cheated, "the compromised home must really have halved an honest learner's norm"
    rep = _check(data, which)
    assert not rep.exact
    assert "guard_clip_mismatch" in _kinds(rep), sorted(_kinds(rep))
    first = next(d for d in rep.divergences if d.kind == "guard_clip_mismatch")
    assert int(first.node_id) == victim


@BOTH
def test_b_a_weight_for_a_contributor_the_rules_refuse_is_caught(tmp_path, which):
    def cheat(guard):
        real = guard.norm_tracker.screen_cohort

        def screen(key, norm_map, **kw):
            out = real(key, norm_map, **kw)
            return {oid: (v if v.ok else GuardVerdict.allow()) for oid, v in out.items()}
        guard.norm_tracker.screen_cohort = screen

    data = _run(tmp_path, cheat=cheat, norm_gain=_gain)
    kept = _rows(data, lambda c: c.accepted and int(c.node_id) == HUGE and float(c.weight) > 0.0)
    assert kept, "the compromised home must really have merged the learner the rules refuse, with a weight"
    rep = _check(data, which)
    assert not rep.exact
    assert "guard_expected_reject" in _kinds(rep), sorted(_kinds(rep))
    assert any(d.kind == "guard_expected_reject" and int(d.node_id) == HUGE for d in rep.divergences)


@BOTH
def test_c_a_contributor_left_out_of_the_record_is_caught(tmp_path, which):
    victim = 1004
    data = _run(tmp_path, norm_gain=_gain, hide=lambda r, n: n == victim and r == 3)
    assert not _rows(data, lambda c: int(c.node_id) == victim and c.offer_id in
                     {a["offer_id"] for a in data["acked"] if a["version"] == 2}), "the offer must be in no record"
    rep = _check(data, which)
    assert not rep.exact
    assert _kinds(rep) == {"dropped_acknowledged_offer"}, sorted(_kinds(rep))
    assert [int(d.node_id) for d in rep.divergences] == [victim]


@BOTH
def test_d_a_copied_offer_counted_twice_is_caught(tmp_path, which):
    copier, source = 1007, 1002
    overrides = {"young_ramp_rounds": 0}

    honest = _run(tmp_path / "honest", copy_of={copier: source}, policy_overrides=overrides)
    w = {int(c.node_id): float(c.weight) for c in honest["records"][-1].contributors if c.accepted}
    assert min(w[copier], w[source]) < 0.2 * max(w[copier], w[source]), "the sealed rules give the later copy a twentieth"
    rep_h = _check(honest, which)
    assert rep_h.exact, [d.to_dict() for d in rep_h.divergences[:4]]

    def cheat(guard):
        real = guard.dedup.screen_precomputed_round

        def screen(scope, **kw):
            verdicts, stats, digests = real(scope, **kw)
            return {oid: GuardVerdict.allow() for oid in verdicts}, stats, digests
        guard.dedup.screen_precomputed_round = screen

    data = _run(tmp_path / "cheat", cheat=cheat, copy_of={copier: source}, policy_overrides=overrides)
    w = {int(c.node_id): float(c.weight) for c in data["records"][-1].contributors if c.accepted}
    assert w[copier] == pytest.approx(w[source]) and w[copier] > 0.0, "the compromised home counts the copy in full"
    rep = _check(data, which)
    assert not rep.exact
    assert "guard_weight_unexplained" in _kinds(rep), sorted(_kinds(rep))


@BOTH
def test_grant_scope_sealed_an_honest_run_is_exact_and_needs_the_grant_records(tmp_path, which):
    reciter = 1003
    data = _run(tmp_path, norm_gain=_gain, grants=True, recite=lambda r, n: n == reciter and r == 3)
    reused = _rows(data, lambda c: int(c.node_id) == reciter and str(c.disposition).startswith("rejected:guard_grant_reused"))
    assert [v for v, _c in reused] == [3], "the sealed rules refuse the offer that cites a consumed grant"
    rep = _check(data, which)
    assert rep.exact, [d.to_dict() for d in rep.divergences[:4]]
    # without the data authority's records the checker says the run is not checkable; it does not pass it
    rep2 = _check({**data, "withhold_grant_records": True}, which)
    assert not rep2.exact and "guard_not_modelled" in _kinds(rep2)


@BOTH
def test_grant_scope_sealed_a_consumed_grant_counted_again_is_caught(tmp_path, which):
    reciter = 1003

    def cheat(guard):
        real = guard.grants.verify_trunk_grant_ids

        def verify(identity, fragment_id, grant_ids, **kw):
            consumed = guard.grants._consumed_trunk_grants
            held = {(g, f) for (g, f) in consumed if g in set(grant_ids)}
            consumed.difference_update(held)           # the compromised home forgets the grant was used
            try:
                return real(identity, fragment_id, grant_ids, **kw)
            finally:
                consumed.update(held)
        guard.grants.verify_trunk_grant_ids = verify

    data = _run(tmp_path, cheat=cheat, norm_gain=_gain, grants=True, recite=lambda r, n: n == reciter and r == 3)
    again = _rows(data, lambda c: int(c.node_id) == reciter and c.accepted and float(c.weight) > 0.0)
    assert 3 in [v for v, _c in again], "the compromised home must really have merged the offer citing a consumed grant"
    rep = _check(data, which)
    assert not rep.exact
    assert any(d.kind == "guard_expected_reject" and int(d.node_id) == reciter and int(d.version) == 3 for d in rep.divergences), sorted(_kinds(rep))
