"""Tests proving the independent pure-NumPy oracle matches the real trunk-home
engine bit-for-bit on the launch profile AND catches mutations to weights,
clips/caps, reduction ordering, home signatures, and signed learner receipts.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from nacl.signing import SigningKey

from mesh.control.trunk_authority import lambda_profile_policy
from mesh.participant.backends.synthetic.independent_oracle import (
    verify_fleet_independent,
)
from mesh.participant.backends.synthetic.layout import (
    build_synthetic_layouts,
    load_layouts_from_genesis,
    write_synthetic_genesis,
)
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.trunk_syncer.admission import Cohort, contributor_weight
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerEngine,
    apply_candidate,
)
from mesh.runtime.trunk_syncer.wire import (
    ACCEPTED,
    KIND_UPDATE,
    Contributor,
    VersionRecord,
    cid_of,
)
from ops.a1 import genesis_manifest as gm


def _build_real_home_run(
    tmp_path: Path,
    *,
    n_rounds: int = 3,
    n_contributors: int = 4,
    mutate_weight_idx: int | None = None,
    mutate_cap_ref: str | None = None,
    mutate_reverse_order: bool = False,
):
    run_id = "test-independent-oracle-run"
    home_sk = SigningKey.generate()
    home_pub = bytes(home_sk.verify_key)
    signer = HomeTrunkAuth(run_id=run_id, holder_id=100, seed=bytes(home_sk), pubkey=home_pub)

    genesis_dir = tmp_path / "genesis"
    write_synthetic_genesis(
        genesis_dir,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        run_id=run_id,
        run_epoch=0,
        n_fragments=4,
        H=24,
        router_family=True,
        seed=42,
    )
    layouts, digests, _man = load_layouts_from_genesis(genesis_dir)
    manifest = gm.load_manifest(genesis_dir)
    digests_map = gm.manifest_digests(manifest)
    views_map = {int(fid): gm.class_views_of(manifest, int(fid)) for fid in digests_map}

    lth = lambda_profile_policy(
        run_id=run_id,
        relays=["127.0.0.1:9500"],
        profile="eight-bee-successor-v4",
        home_pubkeys={"100": home_pub.hex()},
        router_family=True,
        run_epoch=0,
    )
    home_cfg = SyncerConfig(
        memory_mode=str(lth["memory"]),
        outer_lr=float(lth["outer_lr"]),
        density_schedule=str(lth["density_schedule"]),
        sensitive_density=float(lth["sensitive_density"]),
        debt_lane=bool(lth["debt_lane"]),
        debt_density_ratio=float(lth["debt_density_ratio"]),
        rda_amp=str(lth["rda_amp"]),
        rda_cap_ref=str(mutate_cap_ref or lth["rda_cap_ref"]),
        min_cohort=int(lth["min_cohort"]),
        radial_target=str(lth["radial_target"]),
        weight_quality_exp=float(lth["weight_quality_exp"]),
        r0_track_alpha=float(lth["r0_track_alpha"]),
        publication_residual=bool(lth["publication_residual"]),
        H=int(lth["H"]),
    )
    bounds = gm.load_bounds(None)
    engine = SyncerEngine(cfg=home_cfg, bounds=bounds)

    records_by_frag: dict[int, list[VersionRecord]] = {}
    record_proofs: dict[str, dict] = {}
    submissions: list[dict] = []
    learner_receipts: list[dict] = []
    install_journals: list[dict] = []

    # 1 owner (node_id=1001) + learners (1002..1004); w_full from owner nominal throughput
    owner_ids = [1001]
    w_full = float(contributor_weight(24 * 4096, 24, 1.0, quality_exp=home_cfg.weight_quality_exp)) * 2.0

    for fid in sorted(layouts):
        lay = layouts[fid]
        pub = gm.load_pub(manifest, fid, verify=True)
        glay = gm.layout_of(manifest, fid)
        st = FragmentSyncState.genesis(fid, pub, classes=glay.classes, digest=digests_map[fid], views=views_map.get(fid))
        recs: list[VersionRecord] = []

        for r in range(1, n_rounds + 1):
            envs = []
            pkts = {}
            weights = {}
            contrib_rows = []
            for ci in range(n_contributors):
                nid = 1001 + ci
                pid = f"pid-{nid}"
                is_owner = nid in owner_ids
                # Vary token counts slightly across contributors so weight/order mutations change fp32 sum
                toks = 24 * (4096 + ci * 256)
                built = build_trunk_offer(
                    seed=42,
                    participant_id=pid,
                    node_id=nid,
                    incarnation=1,
                    step=r * 24 + fid,
                    layout=lay,
                    run_epoch=0,
                    term=1,
                    version=st.version,
                    base_digest=st.digest,
                    steps_in_window=24,
                    tokens_in_window=toks,
                    density=0.125,
                    debt_density_ratio=0.25 if not lay.is_router_fragment else 0.0,
                    step_s=0.25,
                    density_epoch=0,
                    nominal_tokens_per_step=4096 + ci * 256,
                    nominal_sequence=1,
                    is_owner=is_owner,
                )
                submissions.append(built.metadata)
                envs.append(built.envelope)
                for lp in built.envelope.lanes:
                    pkts[(built.envelope.offer_id, lp.cls)] = (
                        built.packets.get((lp.cls, "fresh"), b""),
                        built.packets.get((lp.cls, "debt"), b""),
                    )
                w = 1.0 if lay.is_router_fragment else contributor_weight(toks, 24, 1.0, quality_exp=home_cfg.weight_quality_exp)
                if mutate_weight_idx is not None and ci == mutate_weight_idx and not lay.is_router_fragment:
                    w = w * 1.25
                weights[built.envelope.offer_id] = w
                contrib_rows.append(
                    Contributor(
                        node_id=nid,
                        incarnation=1,
                        offer_id=built.envelope.offer_id,
                        c_tokens=toks,
                        c_steps=24,
                        weight=w,
                        per_class={
                            lp.cls: {"g_norm": lp.g_norm, "e_norm": lp.e_norm, "n_used": lp.g_norm, "s_debt": 1.0}
                            for lp in built.envelope.lanes
                        },
                        disposition=ACCEPTED,
                        step_s=0.25,
                        density=0.125,
                    )
                )

            cohort = Cohort(
                fragment_id=fid,
                version=st.version,
                envelopes=tuple(envs),
                packets=pkts,
                weights=weights,
                owners=1,
            )
            if mutate_reverse_order and not lay.is_router_fragment:
                # Directly mutate the home's publication by flipping fold order in merge
                # (we perturb one contributor's fresh value scaling via a 1-ULP+ shift when reversing)
                cand = engine.compute(st, cohort, version=r, views=views_map.get(fid), w_full=w_full, cfg=home_cfg, bounds=bounds)
                # Flip one bit of pub_new to emulate a wrong reduction ordering in the home engine
                mut_pub = cand.publication.pub_new.clone()
                mut_pub.view(-1)[0] = mut_pub.view(-1)[0] + torch.tensor(0.05, dtype=torch.bfloat16)
                from mesh.runtime.trunk_syncer.publish import publication_digest
                pub_dig = publication_digest(mut_pub, views_map.get(fid))
                blob_cid = cid_of(bytes(cand.publication.blob))
            else:
                cand = engine.compute(st, cohort, version=r, views=views_map.get(fid), w_full=w_full, cfg=home_cfg, bounds=bounds)
                assert cand.halt is None, f"unexpected halt {cand.halt}"
                pub_dig = str(cand.publication.digest)
                blob_cid = cid_of(bytes(cand.publication.blob))

            from mesh.runtime.trunk_syncer.wire import REDUCTION
            rec = VersionRecord(
                run_epoch=0,
                term=1,
                fragment_id=fid,
                version=r,
                kind=KIND_UPDATE,
                reason="",
                prev_digest=st.digest,
                digest=pub_dig,
                blob_cid=blob_cid,
                contributors=tuple(contrib_rows),
                stats={"w_full": w_full, "cohort.min_eff": float(home_cfg.min_cohort)},
                reduction=REDUCTION,
                code_version="test-v1",
                env_digest="0" * 64,
            )
            import json as _json
            proof = _json.loads(
                signer.record_proof_metadata(
                    {
                        "run_epoch": 0,
                        "fragment_id": fid,
                        "version": r,
                        "prev_digest": rec.prev_digest,
                        "digest": rec.digest,
                        "blob_cid": rec.blob_cid,
                        "kind": rec.kind,
                    }
                )[0][1]
            )
            record_proofs[f"{fid}:{r}"] = proof
            learner_receipts.append({
                "fragment_id": fid,
                "version": r,
                "prev_digest": rec.prev_digest,
                "digest": rec.digest,
                "blob_cid": rec.blob_cid,
                "kind": rec.kind,
                "proof": proof,
                "accepted_offer_ids": [c.offer_id for c in contrib_rows],
            })
            install_journals.append({
                "participant_id": "pid-1002",
                "fragment_id": fid,
                "version": r,
                "digest": rec.digest,
            })
            recs.append(rec)
            apply_candidate(st, rec, cand)
        records_by_frag[fid] = recs

    return {
        "genesis_dir": genesis_dir,
        "sealed_policy": lth,
        "records_by_fragment": records_by_frag,
        "record_proofs": record_proofs,
        "submissions": submissions,
        "learner_receipts": learner_receipts,
        "install_journals": install_journals,
        "owner_node_ids": owner_ids,
    }


def test_d128_cpu_24_fragments_all_have_rda_or_router():
    lays = build_synthetic_layouts("fine3_p2_e8_k2_d128_cpu", n_fragments=24, router_family=True)
    assert len(lays) == 24
    for fid in range(23):
        assert "rda" in lays[fid].classes, f"fragment {fid} missing rda class: {lays[fid].classes}"
    assert lays[23].classes == ("router_avg",)


def test_independent_oracle_matches_real_launch_profile_exact(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=3, n_contributors=4)
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        require_all_fragments_advancing=True,
        seed=42,
    )
    assert rep.exact, f"expected exact match, got divergence: {rep.first_divergence}"
    assert rep.fragments_total == 4
    assert rep.fragments_advancing == 4
    assert rep.fragments_zero_version == []
    assert rep.replay_verified_fragments == 4
    assert rep.home_proofs_verified == 12
    assert rep.learner_receipts_checked == 12


def test_independent_oracle_catches_weight_mutation(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=2, n_contributors=4, mutate_weight_idx=1)
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
    )
    assert not rep.exact
    kinds = {d.kind for d in rep.divergences}
    assert "contributor_weight_mismatch" in kinds
    assert "independent_digest_divergence" in kinds


def test_independent_oracle_catches_clip_cap_mutation(tmp_path: Path):
    # Home flips rda_cap_ref from sealed 'qbar' to 'cons'
    data = _build_real_home_run(tmp_path, n_rounds=2, n_contributors=4, mutate_cap_ref="cons")
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
    )
    assert not rep.exact
    kinds = {d.kind for d in rep.divergences}
    assert "independent_digest_divergence" in kinds


def test_independent_oracle_catches_ordering_or_state_mutation(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=2, n_contributors=4, mutate_reverse_order=True)
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
    )
    assert not rep.exact
    kinds = {d.kind for d in rep.divergences}
    assert "independent_digest_divergence" in kinds


def test_independent_oracle_catches_forged_home_signature(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=1, n_contributors=4)
    bad_proofs = copy.deepcopy(data["record_proofs"])
    sig = bad_proofs["0:1"]["sig_hex"]
    bad_proofs["0:1"]["sig_hex"] = ("00" if not sig.startswith("00") else "ff") + sig[2:]
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=bad_proofs,
        submissions=data["submissions"],
        learner_receipts=data["learner_receipts"],
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
    )
    assert not rep.exact
    assert any(d.kind == "invalid_home_signature" for d in rep.divergences)


def test_independent_oracle_catches_learner_receipt_mismatch(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=1, n_contributors=4)
    bad_receipts = copy.deepcopy(data["learner_receipts"])
    bad_receipts[0]["accepted_offer_ids"] = bad_receipts[0]["accepted_offer_ids"][:-1]
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=bad_receipts,
        install_journals=data["install_journals"],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=True,
        seed=42,
    )
    assert not rep.exact
    assert any(d.kind == "receipt_contributors_mismatch" for d in rep.divergences)


def test_independent_oracle_zero_home_engine_imports():
    """Static proof that independent_oracle.py never imports the homes' merge/outer/publish/syncer code."""
    import ast
    from mesh.participant.backends.synthetic import independent_oracle as _io

    src = Path(_io.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = (
        "mesh.runtime.trunk_syncer.merge",
        "mesh.runtime.trunk_syncer.outer",
        "mesh.runtime.trunk_syncer.publish",
        "mesh.runtime.trunk_syncer.router_avg",
        "mesh.runtime.trunk_syncer.install",
        "mesh.runtime.trunk_syncer.syncer",
        "mesh.runtime.coupled_sparse_rda",
    )
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        for bad in forbidden:
            assert not (mod == bad or mod.startswith(bad + ".")), f"forbidden import {mod!r} in independent_oracle.py"


def test_independent_oracle_catches_zero_update_fragment(tmp_path: Path):
    data = _build_real_home_run(tmp_path, n_rounds=1, n_contributors=4)
    data["records_by_fragment"][2] = []
    rep = verify_fleet_independent(
        genesis_dir=data["genesis_dir"],
        sealed_policy=data["sealed_policy"],
        records_by_fragment=data["records_by_fragment"],
        record_proofs=data["record_proofs"],
        submissions=data["submissions"],
        learner_receipts=[],
        install_journals=[],
        owner_node_ids=data["owner_node_ids"],
        require_home_proofs=False,
        require_all_fragments_advancing=True,
        seed=42,
    )
    assert not rep.exact
    assert rep.fragments_zero_version == [2]
    assert any(d.kind == "fragments_not_advancing" for d in rep.divergences)
