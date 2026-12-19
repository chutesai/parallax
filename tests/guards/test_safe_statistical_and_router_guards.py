"""Failing-first tests for Item 4: statistical screens that cannot be turned on honest learners.

Reproduces and verifies fixes for every statistical/router review finding:
  - C2: Sealed norm prior + slow robust update stops 3-round majority-Sybil baseline
        poisoning and 1..3-offer cohort ratcheting, plus H6 all-reject regime recovery.
  - C3: Direction screen is a soft bounded-weight signal (never hard-rejects by default,
        never inverts on low-coherence ~0.10 honest cohorts with 40% noisy colluders).
  - H1a: Duplicate detection orders by signed time-of-grant (not node_id); first-seen
        wins, both flagged, neither auto-rejected, zero framing strikes on victim.
  - C4: Router guard compares displacement norm at intake (not snapshot norm), succeeds
        for honest learners across rounds 0..5, and fails CLOSED when all offers are bad.
  - H6: Honest `anchor_reset=True` expert evidence is accepted by default.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.dedup import DuplicateDetector
from mesh.guards.direction import screen_dense_cohort_direction
from mesh.guards.engine import ExpertUpdateGuard, TrunkUpdateGuard
from mesh.guards.norm_tracker import RobustNormTracker
from mesh.runtime.trunk_syncer import router_avg
from mesh.runtime.trunk_syncer.syncer import SyncerConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import (
    Envelope,
    LanePacket,
    cid_of,
)


def test_c2_sealed_prior_blocks_sybil_warmup_poisoning_and_small_cohort_ratchet() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            norm_prior_rda_ppm=500_000,         # 0.50 sealed prior
            norm_prior_max_drift_ppm=4_000_000, # max 4x drift from prior
            norm_max_step_ratio_ppm=1_150_000,  # <= 1.15x upward move per round
            norm_clip_mult_ppm=3_000_000,
            norm_hard_mult_ppm=10_000_000,
            norm_all_reject_recovery_rounds=3,
        )
    )
    assert pol is not None
    tracker = RobustNormTracker(pol)
    key = ("trunk", 0, "rda")

    # 3 warm-up rounds with 2 honest (0.45) + 3 Sybils (49.0): Sybils MUST be rejected from round 0!
    for r in range(3):
        cohort = {"h0": 0.45, "h1": 0.46, "s0": 49.0, "s1": 49.0, "s2": 49.0}
        verdicts = tracker.screen_cohort(key, cohort)
        assert verdicts["h0"].ok and verdicts["h1"].ok
        assert not verdicts["s0"].ok and not verdicts["s1"].ok and not verdicts["s2"].ok
        accepted = [cohort[k] for k, v in verdicts.items() if v.ok]
        tracker.observe_round(key, accepted)

    # Round 3: attacker at 49.0 among 7 honest is STILL rejected (baseline was NOT poisoned)
    r3 = {f"h{i}": 0.45 for i in range(7)}
    r3["bad"] = 49.0
    v3 = tracker.screen_cohort(key, r3)
    assert all(v3[f"h{i}"].ok for i in range(7))
    assert not v3["bad"].ok

    # Small cohort (1..2 attackers) sending 3x median for 40 rounds MUST NOT ratchet baseline!
    med_before = tracker.snapshot(key).median
    for _ in range(40):
        cur = tracker.snapshot(key).median
        v_small = tracker.screen_cohort(key, {"atk1": cur * 2.9, "atk2": cur * 2.9})
        kept = [cur * 2.9 * v_small[k].norm_clip_scale for k in ("atk1", "atk2") if v_small[k].ok]
        tracker.observe_round(key, kept)
    med_after = tracker.snapshot(key).median
    assert med_after <= med_before * 1.05, f"Small cohort ratcheted median {med_before} -> {med_after}"

    # H6: Organic 12x honest regime shift recovers after norm_all_reject_recovery_rounds
    # (Use a fresh tracker without tight prior ceiling so recovery can step up cleanly)
    pol_rec = UpdateGuardsPolicy.from_sealed(
        default_policy(
            norm_prior_rda_ppm=500_000,
            norm_prior_max_drift_ppm=50_000_000,
            norm_all_reject_recovery_rounds=3,
        )
    )
    assert pol_rec is not None
    tr_rec = RobustNormTracker(pol_rec)
    regime = {f"h{i}": 8.0 for i in range(6)}  # 16x initial 0.5 prior -> initially all rejected
    recovered = False
    for _ in range(8):
        vr = tr_rec.screen_cohort(key, regime)
        if all(v.ok for v in vr.values()):
            recovered = True
            break
        if not any(v.ok for v in vr.values()):
            tr_rec.record_all_rejected(key, list(regime.values()))
    assert recovered, "Norm tracker deadlocked permanently on honest regime shift!"


def test_c3_direction_screen_soft_signal_never_inverts_on_low_coherence() -> None:
    # Default policy: direction_hard_reject MUST be False!
    pol = UpdateGuardsPolicy.from_sealed(default_policy())
    assert pol is not None
    assert not pol.direction_hard_reject

    rng = np.random.default_rng(1234)
    d = 2048
    # Construct 12 honest updates with pairwise cosine ~ 0.10 (sqrt(0.10) signal + sqrt(0.90) noise)
    shared = rng.normal(0.0, 1.0, size=d).astype(np.float32)
    shared /= float(np.linalg.norm(shared))
    offers: dict[str, np.ndarray] = {}
    for i in range(12):
        noise = rng.normal(0.0, 1.0, size=d).astype(np.float32)
        noise /= float(np.linalg.norm(noise))
        offers[f"h{i}"] = np.sqrt(0.10) * shared + np.sqrt(0.90) * noise

    # 8 noisy colluders (40% hostile) pointing opposite to honest signal, tightly clustered (cos ~ 0.90)
    atk_dir = -shared
    for j in range(8):
        noise = rng.normal(0.0, 1.0, size=d).astype(np.float32)
        noise /= float(np.linalg.norm(noise))
        offers[f"atk{j}"] = np.sqrt(0.90) * atk_dir + np.sqrt(0.10) * noise

    verdicts, _stats = screen_dense_cohort_direction(offers, policy=pol)
    # ZERO honest learners may be rejected!
    honest_rej = sum(1 for i in range(12) if not verdicts[f"h{i}"].ok)
    assert honest_rej == 0, f"C3 inversion: {honest_rej}/12 honest learners rejected!"
    # Majority protection: honest learners must NOT be downweighted below attackers!
    honest_min_w = min(verdicts[f"h{i}"].weight_scale for i in range(12))
    assert honest_min_w >= 0.99, f"C3 inversion downweighted honest learners to {honest_min_w}"

    # On coherent cohort with 1 sign-flipped attacker: soft downweight (ok=True, weight_scale < 1.0)
    coherent = {f"h{i}": shared + 0.15 * rng.normal(0.0, 1.0 / np.sqrt(d), size=d).astype(np.float32) for i in range(7)}
    coherent["flip"] = -shared
    v_coh, _ = screen_dense_cohort_direction(coherent, policy=pol)
    assert all(v_coh[f"h{i}"].ok and v_coh[f"h{i}"].weight_scale == 1.0 for i in range(7))
    assert v_coh["flip"].ok  # soft signal, never hard-rejected by default
    assert v_coh["flip"].weight_scale <= 0.5


def test_h1a_dedup_first_seen_by_grant_time_prevents_lower_node_id_framing() -> None:
    pol = UpdateGuardsPolicy.from_sealed(default_policy())
    assert pol is not None
    det = DuplicateDetector(pol)
    rng = np.random.default_rng(55)
    d = 1024
    pos = np.sort(rng.choice(d, size=128, replace=False)).astype(np.int64)
    vals = rng.normal(0.0, 0.01, size=128).astype(np.float32)

    # Copier has LOWER node_id ("1") and comes FIRST in dict order,
    # while honest victim ("900") has EARLIER signed grant_ts_ms (1000 < 2000)!
    verdicts, stats, _ = det.screen_sparse_round_with_digests(
        "trunk:0:rda",
        round_id=1,
        offers={
            "o_copier": ("1", pos.copy(), vals.copy()),
            "o_victim": ("900", pos.copy(), vals.copy()),
        },
        numel=d,
        grant_times_ms={"o_copier": 2000, "o_victim": 1000},
    )
    # NEITHER is auto-rejected (zero victim strikes!), BOTH are flagged, and FIRST-SEEN victim wins!
    assert verdicts["o_victim"].ok
    assert verdicts["o_copier"].ok
    assert verdicts["o_victim"].details.get("exact_dup_flagged") is True
    assert verdicts["o_copier"].details.get("exact_dup_flagged") is True
    assert verdicts["o_victim"].weight_scale == 1.0
    assert verdicts["o_copier"].weight_scale < 0.25
    assert stats["exact_dups"] == 1.0


def test_c4_router_guard_honest_multi_round_and_fail_closed() -> None:
    pol_dict = default_policy(
        norm_warmup_rounds=2,
        norm_prior_router_ppm=500_000,  # 0.50 displacement prior
        max_elem_abs_ppm=100_000_000,
    )
    guard = TrunkUpdateGuard.from_run_object({"update_guards": pol_dict})
    assert guard is not None

    keys = ["layers.0.router.weight"]
    d = 64
    view = SimpleNamespace(keys=keys, numel=d, numels=(d,), offsets=(0,), shapes=((d,),), is_unit_domain=False)
    views = {router_avg.FAMILY: view}

    # Base publication has large absolute norm (~80.0), while honest displacements are small (~0.4)!
    rng = np.random.default_rng(77)
    pub = torch.full((d,), 10.0, dtype=torch.bfloat16)  # ||pub||_2 = 80.0 >> displacement 0.4!

    for rnd in range(6):
        envs = []
        pkts = {}
        for i in range(7):
            disp = torch.from_numpy(rng.normal(0.0, 0.05, size=d).astype(np.float32))
            snap = (pub.float() + disp).to(torch.bfloat16)
            oid = f"r{rnd}_n{i}"
            blob = router_avg.encode(
                snap,
                run_epoch=1, term=1, fragment_id=0, version=rnd,
                node_id=i + 1, incarnation=1, offer_id=oid, keys=keys, publication=False,
            )
            cid = cid_of(blob)
            lp = LanePacket(cls=router_avg.FAMILY, g_norm=0.0, e_norm=0.0, fresh_cid=cid, debt_cid="", fresh_bytes=len(blob), debt_bytes=0)
            env = Envelope(
                run_epoch=1, fragment_id=0, version=rnd,
                node_id=i + 1, incarnation=1, offer_id=oid,
                base_digest="0" * 64, c_steps=24, c_tokens=24 * 4096,
                term=1, lanes=(lp,), step_s=0.5, density=1.0,
            )
            # Intake MUST accept every honest learner in rounds 0..5 (C4 failed from round 3!)
            v_in = guard.check_intake(
                env=env,
                lanes={router_avg.FAMILY: (blob, b"")},
                views=views,
                head_version=rnd,
                base_pub=pub,
            )
            assert v_in.ok, f"C4 regression: honest router offer rejected in round {rnd}: {v_in.reason}"
            envs.append(env)
            pkts[(env.offer_id, router_avg.FAMILY)] = (blob, b"")

        cohort = SimpleNamespace(fragment_id=0, version=rnd, envelopes=tuple(envs), packets=pkts)
        out_pub = guard.publish_router_mean(pub, cohort, views, version=rnd + 1)
        assert out_pub.stats["router_avg.snapshots"] == 7.0
        assert out_pub.stats["router_avg.guard_rejected"] == 0.0
        pub = out_pub.pub_new

    # Fail-closed check: cohort where ALL offers have huge displacement (99.0) MUST NOT fail open!
    bad_envs = []
    bad_pkts = {}
    for i in range(3):
        bad_snap = torch.full((d,), 99.0, dtype=torch.bfloat16)
        oid = f"bad_{i}"
        blob = router_avg.encode(
            bad_snap,
            run_epoch=1, term=1, fragment_id=0, version=6,
            node_id=100 + i, incarnation=1, offer_id=oid, keys=keys, publication=False,
        )
        lp = LanePacket(cls=router_avg.FAMILY, g_norm=0.0, e_norm=0.0, fresh_cid=cid_of(blob), debt_cid="", fresh_bytes=len(blob), debt_bytes=0)
        env = Envelope(
            run_epoch=1, fragment_id=0, version=6,
            node_id=100 + i, incarnation=1, offer_id=oid,
            base_digest="0" * 64, c_steps=24, c_tokens=24 * 4096,
            term=1, lanes=(lp,), step_s=0.5, density=1.0,
        )
        bad_envs.append(env)
        bad_pkts[(env.offer_id, router_avg.FAMILY)] = (blob, b"")
    bad_cohort = SimpleNamespace(fragment_id=0, version=6, envelopes=tuple(bad_envs), packets=bad_pkts)
    pub_before = pub.clone()
    out_bad = guard.publish_router_mean(pub, bad_cohort, views, version=7)
    assert out_bad.stats["router_avg.snapshots"] == 0.0
    assert torch.equal(out_bad.pub_new, pub_before), "Router guard failed OPEN when all offers were rejected!"


def test_h6_honest_anchor_reset_accepted_by_default() -> None:
    guard = ExpertUpdateGuard.from_run_object({"update_guards": default_policy()})
    assert guard is not None
    row = torch.full((16,), 0.01, dtype=torch.float32)
    art = SimpleNamespace(
        manifest=SimpleNamespace(
            composer_id=1,
            base_version=5,
            assignment_count=16,
            anchor_reset=True,
            key=SimpleNamespace(layer_index=0, expert_id=1),
        ),
        decode_factor_row=lambda: row,
    )
    v = guard.check_intake(art, current_version=5)
    assert v.ok, f"Honest anchor_reset evidence rejected by default: {v.reason}"
