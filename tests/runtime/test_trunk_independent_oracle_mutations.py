"""Item 4 / F2 mutation & independence tests for scripts/trunk_independent_oracle.py.

8 distinct standalone tests proving the pure-NumPy oracle:
  1. Imports ZERO code from ``mesh.runtime.trunk_syncer.*``.
  2. Reproduces the exact production ``eight-bee-successor-v4`` profile WITH
     the debt lane ON (``debt_density_ratio=0.25``), verifies Ed25519-signed
     learner receipts, home Ed25519 record proofs, published blobs, and 100%
     reconciliation of relay-acknowledged offers.
  3. Catches a dropped acknowledged offer (omitted from record).
  4. Catches a double-counted offer (duplicate contributor / duplicate offer_id).
  5. Catches a wrong contributor weight.
  6. Catches a wrong outer step (mutated outer_lr).
  7. Catches a wrong density and a wrong / tampered debt lane.
  8. Catches a wrong published blob CID, forged home Ed25519 signature, and
     forged learner receipt Ed25519 signature.
"""
from __future__ import annotations

import ast
import json
from dataclasses import replace as dc_replace
from pathlib import Path

from nacl.signing import SigningKey

from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    KIND_UPDATE,
    SyncerLoopConfig,
    TrunkSyncer,
)
from ops.a1 import genesis_manifest as gm
from scripts import trunk_independent_oracle as IO


def _sign_learner_receipt(
    *,
    learner_sk: SigningKey,
    learner_node_id: int,
    run_id: str,
    rec,
    proof: dict,
) -> dict:
    pub_hex = bytes(learner_sk.verify_key).hex()
    accepted_oids = sorted(str(c.offer_id) for c in rec.contributors if str(c.disposition) == "accepted")
    body = {
        "run_id": str(run_id),
        "fragment_id": int(rec.fragment_id),
        "version": int(rec.version),
        "digest": str(rec.digest),
        "blob_cid": str(rec.blob_cid),
        "kind": str(rec.kind),
        "accepted_offer_ids": accepted_oids,
        "learner_node_id": int(learner_node_id),
        "learner_pubkey_hex": pub_hex,
    }
    preimage = b"mesh-trunk-learner-receipt-v1\0" + json.dumps(
        body, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    out = dict(body)
    out["type"] = "version_receipt"
    out["learner_sig_hex"] = learner_sk.sign(preimage).signature.hex()
    out["proof"] = dict(proof)
    return out


def _run_real_syncer_rounds(
    tmp_path: Path,
    *,
    outer_lr_override: float | None = None,
    debt_lane_override: bool | None = None,
    drop_in_merge: bool = False,
):
    """Run real TrunkSyncer for 2 versions on a regular RDA+AVG fragment with debt ON."""
    gen_dir = tmp_path / "genesis"
    run_id = "f" * 32
    write_synthetic_genesis(
        gen_dir,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        run_id=run_id,
        run_epoch=0,
        n_fragments=24,
        H=4,
        router_family=True,
        seed=4242,
    )
    layouts, _digs, _man = load_layouts_from_genesis(gen_dir)
    fid = next(f for f, lay in sorted(layouts.items()) if "rda" in lay.classes and "avg" in lay.classes)
    lay = layouts[fid]

    manifest = gm.load_manifest(gen_dir)
    views = gm.class_views_of(manifest, fid, block_size=4096, value_bits=4)
    pub0 = gm.load_pub(manifest, fid, verify=True)
    gen_dig = gm.manifest_digests(manifest)[fid]
    st0 = FragmentSyncState.genesis(fid, pub0, classes=sorted(views), digest=gen_dig, views=views)

    home_sk = SigningKey.generate()
    home_pub = bytes(home_sk.verify_key)
    home_auth = HomeTrunkAuth(run_id=run_id, holder_id=0, seed=bytes(home_sk), pubkey=home_pub)
    learner_sk = SigningKey.generate()

    pins = dict(successor.pins("home", profile="eight-bee-successor-v4"))
    if outer_lr_override is not None:
        pins["MESH_TRUNK_OUTER_LR"] = str(outer_lr_override)
    cfg = SyncerConfig.from_env(pins)
    cfg = dc_replace(cfg, min_cohort=2)
    if debt_lane_override is not None:
        cfg = dc_replace(
            cfg,
            debt_lane=bool(debt_lane_override),
            debt_density_ratio=(0.0 if not debt_lane_override else cfg.debt_density_ratio),
        )
    loop_cfg = SyncerLoopConfig(
        H=4,
        tau=1,
        quorum_owners=1,
        min_cohort=2,
        learner_weight=1.0,
        weight_quality_exp=0.0,
        fold_at_intake=True,
        small_fleet_cohort=False,
        density_policy=True,
        deadline_participation=False,
        live_seed_roster=False,
        absolute_every=16,
    )
    roster = {
        1: Member(incarnation=1, weight=1.0, owner=True),
        2: Member(incarnation=1, weight=1.0, owner=False),
        3: Member(incarnation=1, weight=1.0, owner=False),
    }
    tp = {n: ThroughputClass(max_tokens_per_step=16384, nominal_tokens_per_step=8192) for n in roster}

    published_blobs: dict[tuple[int, int], bytes] = {}
    records_list: list = []
    record_proofs: dict[str, dict] = {}
    learner_receipts: list[dict] = []

    class _Tr:
        def __init__(self):
            self.blobs: dict[str, bytes] = {}

        def lease(self, fragment_ids, *, genesis=None, token=None):
            return 1

        def pull_envelopes(self, fragment_ids, since_seq, *, max_envelopes=0, max_bytes=0):
            return []

        def fetch_blob(self, cid: str) -> bytes:
            return self.blobs[cid]

        def publish(self, rec, blob):
            records_list.append(rec)
            if blob is not None:
                published_blobs[(int(rec.fragment_id), int(rec.version))] = bytes(blob)
            md = home_auth.record_proof_metadata(rec.to_dict())
            proof_obj = json.loads(md[0][1])
            record_proofs[f"{int(rec.fragment_id)}:{int(rec.version)}"] = proof_obj
            learner_receipts.append(
                _sign_learner_receipt(
                    learner_sk=learner_sk,
                    learner_node_id=2,
                    run_id=run_id,
                    rec=rec,
                    proof=proof_obj,
                )
            )

        def put_checkpoint(self, ckpt, payloads):
            pass

        def retain_until(self, fragment_id, version):
            pass

    tr = _Tr()
    now_ref = [100.0]
    syncer = TrunkSyncer(
        transport=tr,
        states={fid: st0},
        roster=roster,
        throughput=tp,
        bounds=Bounds("oracle-mut", min_quorum_owners=1),
        run_epoch=0,
        loop_cfg=loop_cfg,
        cfg=cfg,
        views={fid: views},
        clock=lambda: now_ref[0],
    )
    syncer.start(now=now_ref[0])

    submissions = []
    acked_offers = []
    for rnd_idx in range(2):
        cur_v = syncer.state(fid).version
        cur_dig = syncer.state(fid).digest
        for nid in (1, 2, 3):
            built = build_trunk_offer(
                seed=4242,
                participant_id=f"{nid:064x}",
                node_id=nid,
                incarnation=1,
                step=rnd_idx * 4 + 4,
                layout=lay,
                run_epoch=0,
                term=syncer.term,
                version=cur_v,
                base_digest=cur_dig,
                steps_in_window=4,
                tokens_in_window=4 * 8192,
                density=0.125,
                debt_density_ratio=0.25,
                step_s=0.5,
            )
            meta = dict(built.metadata)
            meta.update({
                "term": syncer.term,
                "base_digest": cur_dig,
                "c_steps": 4,
                "c_tokens": 4 * 8192,
                "step_s": 0.5,
                "debt_density_ratio": 0.25,
                "is_owner": nid == 1,
            })
            submissions.append(meta)
            acked_offers.append(meta)
            for (_c, _k), raw in built.packets.items():
                if raw:
                    from mesh.runtime.trunk_syncer.wire import cid_of
                    tr.blobs[cid_of(raw)] = raw
            if drop_in_merge and rnd_idx == 0 and nid == 3:
                continue
            assert syncer.intake(built.envelope, built.packets, now=now_ref[0]) == "admitted"
        now_ref[0] += 60.0
        recs = syncer.tick(now=now_ref[0])
        assert len(recs) == 1 and recs[0].kind == KIND_UPDATE

    sealed_policy = {
        "run_id": run_id,
        "successor_profile": "eight-bee-successor-v4",
        "learner_weight": 1.0,
        "min_cohort": 2,
        "home_pubkeys": {"0": home_pub.hex()},
    }
    return {
        "gen_dir": gen_dir,
        "fid": fid,
        "sealed_policy": sealed_policy,
        "records_by_fragment": {fid: records_list},
        "record_proofs": record_proofs,
        "learner_receipts": learner_receipts,
        "submissions": submissions,
        "acked_offers": acked_offers,
        "published_blobs": published_blobs,
        "owner_node_ids": [1],
    }


def test_independent_oracle_has_zero_trunk_syncer_imports():
    src = Path(IO.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mesh.runtime.trunk_syncer"), f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("mesh.runtime.trunk_syncer"), f"forbidden from-import: {mod}"


def test_independent_oracle_exact_with_signed_receipts_home_proofs_debt_and_accounting(tmp_path: Path):
    run = _run_real_syncer_rounds(tmp_path)
    fid = run["fid"]
    rep = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment=run["records_by_fragment"],
        record_proofs=run["record_proofs"],
        learner_receipts=run["learner_receipts"],
        submissions=run["submissions"],
        acknowledged_offers=run["acked_offers"],
        published_blobs=run["published_blobs"],
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        require_home_proofs=True,
        seed=4242,
    )
    assert rep.exact is True, f"expected exact match, got {rep.first_divergence}"
    assert rep.updates_checked == 2
    assert rep.debt_offers_checked == 6
    assert rep.acknowledged_offers_checked == 6
    assert rep.published_blobs_checked == 2
    assert rep.home_proofs_verified == 2
    assert rep.learner_receipts_checked == 2
    assert rep.offer_accounting["reconciled"] is True
    assert rep.offer_accounting["total_acknowledged"] == 6
    assert rep.offer_accounting["accepted_in_record"] == 6
    assert rep.offer_accounting["unaccounted_missing"] == 0


def test_mutation_dropped_acknowledged_offer_caught(tmp_path: Path):
    run_dropped = _run_real_syncer_rounds(tmp_path, drop_in_merge=True)
    rep_drop = IO.verify_fleet_independent(
        genesis_dir=run_dropped["gen_dir"],
        sealed_policy=run_dropped["sealed_policy"],
        records_by_fragment=run_dropped["records_by_fragment"],
        learner_receipts=run_dropped["learner_receipts"],
        submissions=run_dropped["submissions"],
        acknowledged_offers=run_dropped["acked_offers"],
        owner_node_ids=run_dropped["owner_node_ids"],
        replay_fragments=[run_dropped["fid"]],
        seed=4242,
    )
    assert rep_drop.exact is False
    assert any(d.kind == "dropped_acknowledged_offer" for d in rep_drop.divergences)
    assert rep_drop.offer_accounting["unaccounted_missing"] == 1
    assert rep_drop.offer_accounting["reconciled"] is False


def test_mutation_double_counted_offer_caught(tmp_path: Path):
    run = _run_real_syncer_rounds(tmp_path)
    fid = run["fid"]
    recs_dup = list(run["records_by_fragment"][fid])
    rec0 = recs_dup[0]
    # Same node_id accepted twice under two distinct offer_ids in the same round
    c0 = rec0.contributors[0]
    c0_dup = dc_replace(c0, offer_id=f"{c0.offer_id}-dup")
    dup_contribs = sorted(
        list(rec0.contributors) + [c0_dup],
        key=lambda c: c.sort_key,
    )
    recs_dup[0] = dc_replace(rec0, contributors=tuple(dup_contribs))
    rep_dup = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment={fid: recs_dup},
        submissions=run["submissions"],
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        seed=4242,
    )
    assert rep_dup.exact is False
    assert any(d.kind in ("duplicate_contributor", "double_counted_offer") for d in rep_dup.divergences)


def test_mutation_wrong_contributor_weight_caught(tmp_path: Path):
    run = _run_real_syncer_rounds(tmp_path)
    fid = run["fid"]
    recs_bad_w = list(run["records_by_fragment"][fid])
    rec0 = recs_bad_w[0]
    bad_contribs = list(rec0.contributors)
    bad_contribs[0] = dc_replace(bad_contribs[0], weight=float(bad_contribs[0].weight) * 1.5)
    recs_bad_w[0] = dc_replace(rec0, contributors=tuple(bad_contribs))
    rep_w = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment={fid: recs_bad_w},
        submissions=run["submissions"],
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        seed=4242,
    )
    assert rep_w.exact is False
    assert any("weight" in d.kind for d in rep_w.divergences)


def test_mutation_wrong_outer_step_caught(tmp_path: Path):
    run_outer = _run_real_syncer_rounds(tmp_path, outer_lr_override=0.5)
    rep_outer = IO.verify_fleet_independent(
        genesis_dir=run_outer["gen_dir"],
        sealed_policy=run_outer["sealed_policy"],
        records_by_fragment=run_outer["records_by_fragment"],
        submissions=run_outer["submissions"],
        owner_node_ids=run_outer["owner_node_ids"],
        replay_fragments=[run_outer["fid"]],
        seed=4242,
    )
    assert rep_outer.exact is False
    assert any(d.kind == "independent_digest_divergence" for d in rep_outer.divergences)


def test_mutation_wrong_density_and_wrong_debt_lane_caught(tmp_path: Path):
    # A. Home disables the debt lane while sealed policy requires debt_lane=True
    run_nodebt = _run_real_syncer_rounds(tmp_path / "nodebt", debt_lane_override=False)
    rep_nodebt = IO.verify_fleet_independent(
        genesis_dir=run_nodebt["gen_dir"],
        sealed_policy=run_nodebt["sealed_policy"],
        records_by_fragment=run_nodebt["records_by_fragment"],
        submissions=run_nodebt["submissions"],
        owner_node_ids=run_nodebt["owner_node_ids"],
        replay_fragments=[run_nodebt["fid"]],
        seed=4242,
    )
    assert rep_nodebt.exact is False
    assert any(d.kind == "independent_digest_divergence" for d in rep_nodebt.divergences)

    # B. Tampered debt packet CID in submission metadata
    run_ok = _run_real_syncer_rounds(tmp_path / "debt_cid")
    bad_subs = [dict(s) for s in run_ok["submissions"]]
    for s in bad_subs:
        lc = dict(s.get("lane_cids") or {})
        if "rda" in lc and lc["rda"].get("debt"):
            lc["rda"] = dict(lc["rda"], debt="b2:" + "0" * 64)
            s["lane_cids"] = lc
            break
    rep_dcid = IO.verify_fleet_independent(
        genesis_dir=run_ok["gen_dir"],
        sealed_policy=run_ok["sealed_policy"],
        records_by_fragment=run_ok["records_by_fragment"],
        submissions=bad_subs,
        owner_node_ids=run_ok["owner_node_ids"],
        replay_fragments=[run_ok["fid"]],
        seed=4242,
    )
    assert rep_dcid.exact is False
    assert any(d.kind == "packet_reconstruct_debt_cid_mismatch" for d in rep_dcid.divergences)

    # C. Mutated packet density (0.5 instead of 0.125) vs home's merge
    bad_dens_subs = [dict(s, density=0.5) for s in run_ok["submissions"]]
    for s in bad_dens_subs:
        s.pop("lane_cids", None)  # force full merge/digest check even without CID hint
    rep_dens = IO.verify_fleet_independent(
        genesis_dir=run_ok["gen_dir"],
        sealed_policy=run_ok["sealed_policy"],
        records_by_fragment=run_ok["records_by_fragment"],
        submissions=bad_dens_subs,
        owner_node_ids=run_ok["owner_node_ids"],
        replay_fragments=[run_ok["fid"]],
        seed=4242,
    )
    assert rep_dens.exact is False
    assert any(d.kind == "independent_digest_divergence" for d in rep_dens.divergences)


def test_mutation_wrong_blob_forged_home_proof_and_forged_learner_receipt_caught(tmp_path: Path):
    run = _run_real_syncer_rounds(tmp_path)
    fid = run["fid"]

    # A. Wrong published blob CID
    bad_blobs = dict(run["published_blobs"])
    bad_blobs[(fid, 1)] = b"corrupted-published-blob"
    rep_blob = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment=run["records_by_fragment"],
        submissions=run["submissions"],
        published_blobs=bad_blobs,
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        seed=4242,
    )
    assert rep_blob.exact is False
    assert any(d.kind == "published_blob_cid_mismatch" for d in rep_blob.divergences)

    # B. Forged home Ed25519 signature
    bad_proofs = {k: dict(v) for k, v in run["record_proofs"].items()}
    bad_proofs[f"{fid}:1"]["sig_hex"] = "00" * 64
    rep_sig = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment=run["records_by_fragment"],
        record_proofs=bad_proofs,
        submissions=run["submissions"],
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        require_home_proofs=True,
        seed=4242,
    )
    assert rep_sig.exact is False
    assert any(d.kind == "invalid_home_signature" for d in rep_sig.divergences)

    # C. Forged learner Ed25519 signature on version receipt
    bad_rcpts = [dict(r) for r in run["learner_receipts"]]
    bad_rcpts[0]["learner_sig_hex"] = "ff" * 64
    rep_lrcpt = IO.verify_fleet_independent(
        genesis_dir=run["gen_dir"],
        sealed_policy=run["sealed_policy"],
        records_by_fragment=run["records_by_fragment"],
        record_proofs=run["record_proofs"],
        learner_receipts=bad_rcpts,
        submissions=run["submissions"],
        owner_node_ids=run["owner_node_ids"],
        replay_fragments=[fid],
        require_home_proofs=True,
        seed=4242,
    )
    assert rep_lrcpt.exact is False
    assert any(d.kind == "invalid_learner_receipt_self_signature" for d in rep_lrcpt.divergences)
