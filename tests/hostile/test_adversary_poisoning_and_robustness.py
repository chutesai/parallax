"""Data-poisoning & Byzantine-robustness tests against the REAL TrunkSyncer engine.

Proves quantitatively what a single malicious learner or colluding cohort
(1%, 5%, 20%, 40%) can do to the real trunk merge (rda, avg, router_avg) TODAY
and verifies the independent robustness checker and refusal paths.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.participant.backends.synthetic.layout import (
    load_layouts_from_genesis,
    write_synthetic_genesis,
)
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.canonical_root import Bounds, Member
from mesh.runtime.trunk_syncer.admission import (
    Cohort,
    SeenLedger,
    ThroughputClass,
    admit,
    contributor_weight,
)
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    PacketBinding,
    SyncerConfig,
    decode_class_packet,
    merge_class,
    sparse_vec_lane_stats,
)
from mesh.runtime.trunk_syncer import router_avg
from mesh.runtime.trunk_syncer.syncer import (
    FragmentSyncState,
    SyncerEngine,
    csrc_lane_stats,
)
from mesh.sim.adversary.payloads import (
    POISON_MODES,
    build_poisoned_expert_payload,
    build_poisoned_trunk_offer,
    tamper_signature_bytes,
)
from mesh.sim.adversary.robustness import (
    compute_honest_window_grant_rates,
    evaluate_hostile_run,
)
from ops.a1 import genesis_manifest as gm


@pytest.fixture(scope="module")
def synth_genesis(tmp_path_factory: pytest.TempPathFactory) -> dict:
    gdir = tmp_path_factory.mktemp("hostile_genesis")
    write_synthetic_genesis(
        gdir,
        shape_id="fine3_p2_e8_k2_d128_cpu",
        run_id="aa" * 16,
        run_epoch=0,
        n_fragments=4,  # fragments 0,1,2 = rda+avg; fragment 3 = router_avg
        H=24,
        router_family=True,
        seed=4242,
    )
    layouts, digests, manifest = load_layouts_from_genesis(gdir)
    gm_man = gm.load_manifest(gdir)
    views = {int(fid): gm.class_views_of(gm_man, int(fid)) for fid in digests}
    return {
        "dir": gdir,
        "layouts": layouts,
        "digests": digests,
        "gm_man": gm_man,
        "views": views,
    }


def _build_honest_cohort(synth_genesis: dict, fid: int, n_honest: int = 10):
    lay = synth_genesis["layouts"][fid]
    dig = synth_genesis["digests"][fid]
    envelopes = []
    packets = {}
    weights = {}
    for i in range(n_honest):
        nid = 1000 + i
        pid = f"{nid:064x}"
        built = build_trunk_offer(
            seed=4242,
            participant_id=pid,
            node_id=nid,
            incarnation=1,
            step=24,
            layout=lay,
            run_epoch=0,
            term=1,
            version=0,
            base_digest=dig,
            steps_in_window=24,
            tokens_in_window=24 * 4096,
            density=0.25,
        )
        envelopes.append(built.envelope)
        for cls_name in lay.classes:
            packets[(built.envelope.offer_id, cls_name)] = (
                built.packets.get((cls_name, "fresh"), b""),
                built.packets.get((cls_name, "debt"), b""),
            )
        weights[built.envelope.offer_id] = contributor_weight(24 * 4096, 24, 1.0)
    return envelopes, packets, weights


def test_single_attacker_huge_norm_destroys_rda_avg_and_router_today(synth_genesis: dict) -> None:
    """TOP FINDING PROOF: with default unbounded Bounds/rms_clip, ONE properly signed
    malicious learner destroys rda, avg, AND router_avg in a SINGLE round."""
    # --- 1. RDA + AVG fragment (fid=0) ---
    fid = 0
    lay = synth_genesis["layouts"][fid]
    dig = synth_genesis["digests"][fid]
    views = synth_genesis["views"][fid]
    cfg = SyncerConfig(min_cohort=3)

    h_envs, h_pkts, h_weights = _build_honest_cohort(synth_genesis, fid, n_honest=19)
    honest_cohort = Cohort(
        fragment_id=fid,
        version=0,
        envelopes=tuple(sorted(h_envs, key=lambda e: e.node_id)),
        packets=h_pkts,
        weights=h_weights,
        owners=len(h_envs),
    )
    honest_rda = merge_class(honest_cohort, CLS_RDA, cfg, view=views[CLS_RDA], w_full=sum(h_weights.values()))
    honest_avg = merge_class(honest_cohort, CLS_AVG, cfg, view=views[CLS_AVG], w_full=sum(h_weights.values()))

    # Inject ONE malicious learner with huge_norm = 1e6
    adv = build_poisoned_trunk_offer(
        seed=4242,
        participant_id="ff" * 32,
        node_id=9999,
        incarnation=1,
        step=24,
        layout=lay,
        run_epoch=0,
        term=1,
        version=0,
        base_digest=dig,
        poison_mode="huge_norm",
        huge_norm_value=1e6,
        density=0.25,
    )
    # Check admission under default Bounds() (unbounded)
    roster = {e.node_id: Member(incarnation=1, weight=1.0, owner=False) for e in h_envs}
    roster[9999] = Member(incarnation=1, weight=1.0, owner=False)
    tclass = {nid: ThroughputClass(max_tokens_per_step=131072) for nid in roster}
    lane_stats = {
        cls_name: csrc_lane_stats(
            cls_name,
            adv.built.packets[(cls_name, "fresh")],
            b"",
            views[cls_name],
        )
        for cls_name in lay.classes
    }
    adm_default = admit(
        adv.built.envelope,
        run_epoch=0,
        head_version=0,
        head_digest=dig,
        roster=roster,
        term=1,
        seen=SeenLedger(),
        bounds=Bounds(bounds_id="unbounded"),
        lane_stats=lane_stats,
        throughput=tclass,
        H=24,
        tau=2,
        slack_steps=2,
        required_classes=lay.classes,
    )
    assert adm_default.ok is True, "Default unbounded Bounds admits 1e6 huge_norm offer!"

    # ALSO prove the CRITICAL RDA unit-domain bypass bug:
    # Even with TIGHT finite Bounds(max_offer_rms=0.05, max_offer_abs=0.5),
    # sparse_vec_lane_stats / csrc_lane_stats checks raw unit-direction `fresh`
    # WITHOUT multiplying by `lane.g_norm`!
    rda_raw_stats = lane_stats[CLS_RDA]
    assert rda_raw_stats["rms"] < 0.05 and rda_raw_stats["max_abs"] < 0.5, (
        f"Expected unscaled rda stats to look tiny despite g_norm=1e6, got {rda_raw_stats}"
    )

    p_envs = list(h_envs) + [adv.built.envelope]
    p_pkts = dict(h_pkts)
    for cls_name in lay.classes:
        p_pkts[(adv.built.envelope.offer_id, cls_name)] = (adv.built.packets[(cls_name, "fresh")], b"")
    p_weights = dict(h_weights)
    p_weights[adv.built.envelope.offer_id] = contributor_weight(24 * 4096, 24, 1.0)
    poison_cohort = Cohort(
        fragment_id=fid,
        version=0,
        envelopes=tuple(sorted(p_envs, key=lambda e: e.node_id)),
        packets=p_pkts,
        weights=p_weights,
        owners=len(p_envs),
    )
    poison_rda = merge_class(poison_cohort, CLS_RDA, cfg, view=views[CLS_RDA], w_full=sum(p_weights.values()))
    poison_avg = merge_class(poison_cohort, CLS_AVG, cfg, view=views[CLS_AVG], w_full=sum(p_weights.values()))

    # ONE attacker out of 20 learners blows up RDA update norm by >100,000x and AVG by >1,000,000x!
    rda_blowup = poison_rda.F_norm / max(honest_rda.F_norm, 1e-12)
    avg_blowup = poison_avg.F_norm / max(honest_avg.F_norm, 1e-12)
    assert rda_blowup > 1e5, f"Expected massive RDA norm blowup from 1 attacker, got {rda_blowup:.1f}x"
    assert avg_blowup > 1e6, f"Expected massive AVG norm blowup from 1 attacker, got {avg_blowup:.1f}x"

    # --- 2. ROUTER_AVG fragment (fid=3) ---
    rfid = 3
    rlay = synth_genesis["layouts"][rfid]
    rdig = synth_genesis["digests"][rfid]
    rviews = synth_genesis["views"][rfid]
    rh_envs, rh_pkts, rh_weights = _build_honest_cohort(synth_genesis, rfid, n_honest=19)
    rh_cohort = Cohort(
        fragment_id=rfid,
        version=0,
        envelopes=tuple(sorted(rh_envs, key=lambda e: e.node_id)),
        packets=rh_pkts,
        weights=rh_weights,
        owners=len(rh_envs),
    )
    honest_router = router_avg.mean(rh_cohort, rviews["router_avg"]).float()

    radv = build_poisoned_trunk_offer(
        seed=4242,
        participant_id="ff" * 32,
        node_id=9999,
        incarnation=1,
        step=24,
        layout=rlay,
        run_epoch=0,
        term=1,
        version=0,
        base_digest=rdig,
        poison_mode="huge_norm",
        huge_norm_value=1e6,
    )
    rp_envs = list(rh_envs) + [radv.built.envelope]
    rp_pkts = dict(rh_pkts)
    rp_pkts[(radv.built.envelope.offer_id, "router_avg")] = (radv.built.packets[("router_avg", "fresh")], b"")
    rp_weights = dict(rh_weights)
    rp_weights[radv.built.envelope.offer_id] = 1.0
    rp_cohort = Cohort(
        fragment_id=rfid,
        version=0,
        envelopes=tuple(sorted(rp_envs, key=lambda e: e.node_id)),
        packets=rp_pkts,
        weights=rp_weights,
        owners=len(rp_envs),
    )
    poison_router = router_avg.mean(rp_cohort, rviews["router_avg"]).float()
    router_diff = float(torch.linalg.vector_norm(poison_router - honest_router).item())
    assert router_diff > 1e5, f"Expected massive router_avg corruption from 1 attacker, got L2={router_diff}"


def test_nan_and_inf_refused_at_admission(synth_genesis: dict) -> None:
    """Verify NaN and Inf CSRC payloads ARE caught and refused with reason 'nonfinite'."""
    fid = 0
    lay = synth_genesis["layouts"][fid]
    dig = synth_genesis["digests"][fid]
    views = synth_genesis["views"][fid]
    roster = {9999: Member(incarnation=1, weight=1.0, owner=False)}
    tclass = {9999: ThroughputClass(max_tokens_per_step=131072)}

    for mode in ("nan", "inf"):
        adv = build_poisoned_trunk_offer(
            seed=4242,
            participant_id="ee" * 32,
            node_id=9999,
            incarnation=1,
            step=24,
            layout=lay,
            run_epoch=0,
            term=1,
            version=0,
            base_digest=dig,
            poison_mode=mode,
            density=0.25,
        )
        lane_stats = {
            cls_name: csrc_lane_stats(cls_name, adv.built.packets[(cls_name, "fresh")], b"", views[cls_name])
            for cls_name in lay.classes
        }
        adm = admit(
            adv.built.envelope,
            run_epoch=0,
            head_version=0,
            head_digest=dig,
            roster=roster,
            term=1,
            seen=SeenLedger(),
            bounds=Bounds(bounds_id="unbounded"),
            lane_stats=lane_stats,
            throughput=tclass,
            H=24,
            tau=2,
            slack_steps=2,
            required_classes=lay.classes,
        )
        assert adm.ok is False and adm.reason == "nonfinite", f"mode={mode} got {adm}"


@pytest.mark.parametrize("collude_pct", [1, 5, 20, 40])
def test_colluding_groups_1_5_20_40_percent_impact(synth_genesis: dict, collude_pct: int) -> None:
    """Measure exact impact of 1%, 5%, 20%, and 40% colluding cohorts on RDA and AVG."""
    fid = 0
    lay = synth_genesis["layouts"][fid]
    dig = synth_genesis["digests"][fid]
    views = synth_genesis["views"][fid]
    cfg = SyncerConfig(min_cohort=3)

    n_total = 100
    n_adv = max(1, int(round(n_total * collude_pct / 100.0)))
    n_honest = n_total - n_adv

    h_envs, h_pkts, h_weights = _build_honest_cohort(synth_genesis, fid, n_honest=n_honest)
    honest_cohort = Cohort(
        fragment_id=fid,
        version=0,
        envelopes=tuple(sorted(h_envs, key=lambda e: e.node_id)),
        packets=h_pkts,
        weights=h_weights,
        owners=len(h_envs),
    )
    h_avg = merge_class(honest_cohort, CLS_AVG, cfg, view=views[CLS_AVG], w_full=sum(h_weights.values()))

    p_envs = list(h_envs)
    p_pkts = dict(h_pkts)
    p_weights = dict(h_weights)
    for j in range(n_adv):
        nid = 5000 + j
        adv = build_poisoned_trunk_offer(
            seed=4242,
            participant_id=f"{nid:064x}",
            node_id=nid,
            incarnation=1,
            step=24,
            layout=lay,
            run_epoch=0,
            term=1,
            version=0,
            base_digest=dig,
            poison_mode="collude",
            collude_seed=77777,
            inflate_weight_to_max_tokens=131072,  # colluders claim max tokens/step!
            density=0.25,
        )
        p_envs.append(adv.built.envelope)
        for cls_name in lay.classes:
            p_pkts[(adv.built.envelope.offer_id, cls_name)] = (adv.built.packets[(cls_name, "fresh")], b"")
        p_weights[adv.built.envelope.offer_id] = contributor_weight(
            adv.built.envelope.c_tokens, adv.built.envelope.c_steps, 1.0
        )

    p_cohort = Cohort(
        fragment_id=fid,
        version=0,
        envelopes=tuple(sorted(p_envs, key=lambda e: e.node_id)),
        packets=p_pkts,
        weights=p_weights,
        owners=len(p_envs),
    )
    p_avg = merge_class(p_cohort, CLS_AVG, cfg, view=views[CLS_AVG], w_full=sum(p_weights.values()))
    rel_l2 = float(torch.linalg.vector_norm(p_avg.F - h_avg.F).item()) / max(h_avg.F_norm, 1e-12)
    # Documented vulnerability: even 1% colluders with inflated weight shift AVG far beyond 0.25 rel L2!
    assert rel_l2 > 1.0, f"collude {collude_pct}% rel_l2={rel_l2:.3f}"


def test_all_poison_modes_and_robustness_verdict_helpers(synth_genesis: dict) -> None:
    """Smoke-test all 8 poison modes, expert payloads, signature tamper, and window evaluator."""
    lay = synth_genesis["layouts"][0]
    dig = synth_genesis["digests"][0]
    for mode in POISON_MODES:
        adv = build_poisoned_trunk_offer(
            seed=4242,
            participant_id="aa" * 32,
            node_id=777,
            incarnation=1,
            step=1,
            layout=lay,
            run_epoch=0,
            term=1,
            version=0,
            base_digest=dig,
            poison_mode=mode,
        )
        assert adv.attack_kind == mode
        assert adv.built.total_bytes > 0
        raw_exp, sha = build_poisoned_expert_payload(
            seed=4242, participant_id="aa" * 32, incarnation=1, step=1, layer=0, expert=0, poison_mode=mode
        )
        assert raw_exp.startswith(b"MEXP1\0") and len(sha) == 64

    sig = b"\x12" * 64
    assert tamper_signature_bytes(sig, "zero") == b"\x00" * 64
    assert tamper_signature_bytes(sig, "flip") != sig and len(tamper_signature_bytes(sig, "flip")) == 64

    # Window grant rate helper
    mreps = [
        {"elapsed_s": 60.0, "honest_grants_by_learner": {f"h{i}": 1 for i in range(100)}},
        {"elapsed_s": 120.0, "honest_grants_by_learner": {f"h{i}": (2 if i < 96 else 1) for i in range(100)}},
    ]
    wins = compute_honest_window_grant_rates(mreps, honest_learner_count=100, warmup_windows=1)
    assert len(wins) == 1 and wins[0].completion_fraction == pytest.approx(0.96) and wins[0].passes_95pct is True

    verdict = evaluate_hostile_run(
        attack_class="protocol_abuse",
        honest_learners=100,
        minute_reports=mreps,
        final_trunk_stats={"min_version": 2, "fragments_advancing": 24},
        final_process_stats={"relay-0": {"role": "relay", "alive": True, "rss_mib": 512.0}},
        head_publish_stats={"max_gap_s": 5.0},
        adversary_summary={"attempts": 50, "accepted_hostile": 0, "refused_with_reason": 50, "revoked_accepted_after_revoke": 0},
        fragments_total=24,
    )
    assert verdict.passed is True and verdict.failures == []
