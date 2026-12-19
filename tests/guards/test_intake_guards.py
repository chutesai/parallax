"""Failing-first tests for cheap O(size) intake guards (2a, 2b, 2f):
  - 2a: finiteness, dtype, strict codec range (hq4 [-7,7], ternary {-1,0,1}),
        max element abs, g_norm ceiling & consistency, e_norm ratio cap, expert factor abs cap
  - 2b: sparsity k bounds & index validity against scheduled density, grant scope check
        (only granted fragments/experts), c_tokens / assignment_count caps, anchor_reset auth
  - 2f: staleness bounds (version lag & timestamp skew), per-identity submission caps
        (per round and per hour), and per-identity cohort weight-share cap
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
from mesh.guards.intake import (
    GrantScopeRegistry,
    IntakeRateLimiter,
    cap_cohort_weight_shares,
    check_expert_evidence_intake,
    check_trunk_offer_intake,
)
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.trunk_syncer.merge import (
    CLS_AVG,
    CLS_RDA,
    FragmentClassView,
    encode_class_packets,
)
from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of


def _views() -> dict[str, FragmentClassView]:
    return {
        CLS_RDA: FragmentClassView(
            fragment_id=0, cls=CLS_RDA, numel=384,
            keys=("w_rda",), offsets=(0,), numels=(256,), shapes=((256,),),
            block_size=64, value_bits=4,
        ),
        CLS_AVG: FragmentClassView(
            fragment_id=0, cls=CLS_AVG, numel=384,
            keys=("w_avg",), offsets=(256,), numels=(128,), shapes=((128,),),
            block_size=64, value_bits=4,
        ),
    }


def _make_offer(
    *,
    node_id: int = 1,
    g_norm: float | None = None,
    e_norm: float | None = None,
    avg_scale: float = 0.01,
    density: float = 0.25,
    version: int = 5,
    c_tokens: int = 24 * 4096,
    c_steps: int = 24,
    incarnation: int = 1,
) -> tuple[Envelope, dict[tuple[str, str], bytes]]:
    views = _views()
    gen = torch.Generator().manual_seed(100 + node_id)
    v_rda = torch.randn(256, generator=gen) * 0.01
    v_avg = torch.randn(128, generator=gen) * avg_scale
    n_rda = float(torch.linalg.vector_norm(v_rda).item())
    n_avg = float(torch.linalg.vector_norm(v_avg).item())
    fresh_rda = encode_class_packets([v_rda / max(n_rda, 1e-12)], views[CLS_RDA], density=density, box_id=node_id, boundary_index=version + 1, semantic="fresh", applied_seq=version)
    debt_rda = encode_class_packets([v_rda * 0.1], views[CLS_RDA], density=0.125, box_id=node_id, boundary_index=version + 1, semantic="debt", applied_seq=version)
    fresh_avg = encode_class_packets([v_avg], views[CLS_AVG], density=density, box_id=node_id, boundary_index=version + 1, semantic="fresh", applied_seq=version)
    pkts = {
        (CLS_RDA, "fresh"): fresh_rda,
        (CLS_RDA, "debt"): debt_rda,
        (CLS_AVG, "fresh"): fresh_avg,
    }
    lanes = (
        LanePacket(cls=CLS_AVG, g_norm=n_avg, e_norm=0.0, fresh_cid=cid_of(fresh_avg), debt_cid="", fresh_bytes=len(fresh_avg), debt_bytes=0),
        LanePacket(
            cls=CLS_RDA,
            g_norm=n_rda if g_norm is None else g_norm,
            e_norm=(n_rda * 0.1) if e_norm is None else e_norm,
            fresh_cid=cid_of(fresh_rda),
            debt_cid=cid_of(debt_rda),
            fresh_bytes=len(fresh_rda),
            debt_bytes=len(debt_rda),
        ),
    )
    env = Envelope(
        run_epoch=1, term=1, fragment_id=0, version=version, node_id=node_id,
        incarnation=incarnation, offer_id=f"o-{node_id}-v{version}-i{incarnation}",
        c_tokens=c_tokens, c_steps=c_steps, base_digest="a" * 64,
        lanes=lanes, step_s=0.5, density=density,
    )
    return env, pkts


def test_trunk_intake_blocks_gnorm_bypass_and_enorm_blowup() -> None:
    pol = UpdateGuardsPolicy.from_sealed(default_policy(max_g_norm_ppm=10_000_000))
    assert pol is not None
    views = _views()

    # Honest offer passes
    env_ok, pkts_ok = _make_offer(node_id=1)
    res_ok = check_trunk_offer_intake(env_ok, pkts_ok, views, pol, head_version=5, expected_density=0.25)
    assert res_ok.ok, res_ok.reason

    # g_norm = 1e5 bypass rejected!
    env_gn, pkts_gn = _make_offer(node_id=2, g_norm=1e5)
    res_gn = check_trunk_offer_intake(env_gn, pkts_gn, views, pol, head_version=5, expected_density=0.25)
    assert not res_gn.ok and "g_norm" in res_gn.reason

    # e_norm = 1e20 blowup rejected!
    env_en, pkts_en = _make_offer(node_id=3, e_norm=1e20)
    res_en = check_trunk_offer_intake(env_en, pkts_en, views, pol, head_version=5, expected_density=0.25)
    assert not res_en.ok and "e_norm" in res_en.reason

    # Huge element value on avg rejected!
    env_el, pkts_el = _make_offer(node_id=4, avg_scale=500.0)
    res_el = check_trunk_offer_intake(env_el, pkts_el, views, pol, head_version=5, expected_density=0.25)
    assert not res_el.ok and "elem_abs" in res_el.reason


def test_trunk_intake_enforces_sparsity_and_strict_hq4_range() -> None:
    pol = UpdateGuardsPolicy.from_sealed(default_policy(density_tolerance_ppm=200_000))
    assert pol is not None
    views = _views()

    # Density 0.75 when expected is 0.25 -> rejected!
    env_d, pkts_d = _make_offer(node_id=1, density=0.75)
    res_d = check_trunk_offer_intake(env_d, pkts_d, views, pol, head_version=5, expected_density=0.25)
    assert not res_d.ok and "sparsity" in res_d.reason

    # Inject illegal int4 -8 nibble into a CSRC frame -> rejected under strict codec range
    pkt = wire.Packet(
        sparse=True,
        k=16,
        values=np.full((4, 16), -8, dtype=np.int8),
        scales=np.full((4,), 1e-3, dtype=np.float32),
        indices=np.tile(np.arange(16, dtype=np.uint16), (4, 1)),
    )
    bad_contrib = wire.Contribution(
        fragment_id=0, boundary_index=6, box_id=1,
        geometry_hash=views[CLS_RDA].geometry_hash(),
        semantic_hash=wire.semantic_hash({"encoder": "trunk-syncer-test", "cls": CLS_RDA, "lane": "fresh"}),
        topology_digest=0, ref_hash=0, applied_seq=5,
        summary=np.zeros(8, dtype=np.float32),
        block_size=64, value_bits=4,
        keys=[wire.ContributionKey(numel=256, n_blocks=4, lane=wire.LANE_NORMAL, fresh=pkt, debt=None)],
    )
    bad_raw = wire.encode_contribution_buffered(bad_contrib)
    env_ok, pkts_ok = _make_offer(node_id=1)
    bad_pkts = dict(pkts_ok)
    bad_pkts[(CLS_RDA, "fresh")] = bad_raw
    bad_lanes = tuple(
        LanePacket(
            cls=lp.cls, g_norm=lp.g_norm, e_norm=lp.e_norm,
            fresh_cid=cid_of(bad_raw) if lp.cls == CLS_RDA else lp.fresh_cid,
            debt_cid=lp.debt_cid,
            fresh_bytes=len(bad_raw) if lp.cls == CLS_RDA else lp.fresh_bytes,
            debt_bytes=lp.debt_bytes,
        )
        for lp in env_ok.lanes
    )
    bad_env = Envelope(**{**env_ok.__dict__, "lanes": bad_lanes})
    res_bad = check_trunk_offer_intake(bad_env, bad_pkts, views, pol, head_version=5, expected_density=0.25)
    assert not res_bad.ok and "codec_range" in res_bad.reason


def test_grant_scope_staleness_and_rate_caps() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            enforce_grant_scope=True,
            max_version_lag=2,
            max_submissions_per_round=2,
            max_submissions_per_hour=3,
            max_weight_share_ppm=250_000,
        )
    )
    assert pol is not None
    views = _views()
    grants = GrantScopeRegistry()
    grants.grant_trunk("1", fragment_id=0, max_tokens=24 * 4096)
    limiter = IntakeRateLimiter()

    # Granted fragment passes
    env1, pkts1 = _make_offer(node_id=1, version=5)
    r1 = check_trunk_offer_intake(
        env1, pkts1, views, pol, head_version=6, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1000.0,
    )
    assert r1.ok, r1.reason

    # Ungranted node rejected
    env2, pkts2 = _make_offer(node_id=2, version=5)
    r2 = check_trunk_offer_intake(
        env2, pkts2, views, pol, head_version=6, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1001.0,
    )
    assert not r2.ok and "grant_scope" in r2.reason

    # Tokens exceeding granted tokens rejected
    env_tok, pkts_tok = _make_offer(node_id=1, version=5, c_tokens=50 * 8192)
    r_tok = check_trunk_offer_intake(
        env_tok, pkts_tok, views, pol, head_version=6, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1002.0,
    )
    assert not r_tok.ok and "tokens" in r_tok.reason

    # Stale version lag > 2 rejected (head_version=8, offer version=5 -> lag=3)
    r_stale = check_trunk_offer_intake(
        env1, pkts1, views, pol, head_version=8, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1003.0,
    )
    assert not r_stale.ok and "stale" in r_stale.reason

    # Per-round cap (max 2): 2nd ok, 3rd rejected
    assert check_trunk_offer_intake(
        env1, pkts1, views, pol, head_version=5, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1004.0,
    ).ok
    r_round_cap = check_trunk_offer_intake(
        env1, pkts1, views, pol, head_version=5, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1005.0,
    )
    assert not r_round_cap.ok and "round_cap" in r_round_cap.reason

    # Per-hour cap (max 3): new round version=6 ok (total=3), version=7 rejected
    env_v6, pkts_v6 = _make_offer(node_id=1, version=6)
    assert check_trunk_offer_intake(
        env_v6, pkts_v6, views, pol, head_version=6, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1006.0,
    ).ok
    env_v7, pkts_v7 = _make_offer(node_id=1, version=7)
    r_hr_cap = check_trunk_offer_intake(
        env_v7, pkts_v7, views, pol, head_version=7, expected_density=0.25,
        grant_registry=grants, rate_limiter=limiter, now_s=1007.0,
    )
    assert not r_hr_cap.ok and "hourly_cap" in r_hr_cap.reason

    # Weight share cap: 1 node claiming 1000 vs 7 honest nodes claiming 10 -> capped at <= 25% of total!
    raw_w = {f"h{i}": 10.0 for i in range(7)}
    raw_w["attacker"] = 1000.0
    capped = cap_cohort_weight_shares(raw_w, max_share=pol.max_weight_share)
    total = sum(capped.values())
    assert capped["attacker"] / total <= pol.max_weight_share + 1e-6


def test_expert_evidence_intake_guards() -> None:
    pol = UpdateGuardsPolicy.from_sealed(
        default_policy(
            enforce_grant_scope=True,
            max_assignment_count_cap=256,
            max_expert_factor_abs_ppm=5_000_000,
            allow_unauthenticated_anchor_reset=False,
        )
    )
    assert pol is not None
    grants = GrantScopeRegistry()
    grants.grant_expert("1", layer=2, expert=5, max_assignments=256)

    # Honest evidence passes
    ok_art = encode_federated_head_evidence(
        torch.randn(64) * 0.1,
        run_id="r1", membership_epoch=1, key=ExpertStateKey(2, 5),
        composer_id=1, base_version=10, snapshot_sequence=1,
        source_step=10, assignment_count=32, total_assignment_count=64,
        codec="bf16",
    ).artifact
    assert check_expert_evidence_intake(ok_art, pol, current_version=10, grant_registry=grants).ok

    # Huge assignment_count=10^8 rejected!
    bad_cnt = encode_federated_head_evidence(
        torch.randn(64) * 0.1,
        run_id="r1", membership_epoch=1, key=ExpertStateKey(2, 5),
        composer_id=1, base_version=10, snapshot_sequence=2,
        source_step=10, assignment_count=10**8, total_assignment_count=10**8,
        codec="bf16",
    ).artifact
    r_cnt = check_expert_evidence_intake(bad_cnt, pol, current_version=10, grant_registry=grants)
    assert not r_cnt.ok and "assignment_count" in r_cnt.reason

    # Huge finite factor value (1e4 -> overflows B@A) rejected!
    bad_val = encode_federated_head_evidence(
        torch.full((64,), 1000.0),
        run_id="r1", membership_epoch=1, key=ExpertStateKey(2, 5),
        composer_id=1, base_version=10, snapshot_sequence=3,
        source_step=10, assignment_count=16, total_assignment_count=64,
        codec="bf16",
    ).artifact
    r_val = check_expert_evidence_intake(bad_val, pol, current_version=10, grant_registry=grants)
    assert not r_val.ok and "factor_abs" in r_val.reason

    # Unauthenticated anchor_reset rejected!
    bad_rst = encode_federated_head_evidence(
        torch.randn(64) * 0.1,
        run_id="r1", membership_epoch=1, key=ExpertStateKey(2, 5),
        composer_id=1, base_version=10, snapshot_sequence=4,
        source_step=10, assignment_count=16, total_assignment_count=64,
        codec="bf16", anchor_reset=True, reset_generation=1,
    ).artifact
    r_rst = check_expert_evidence_intake(bad_rst, pol, current_version=10, grant_registry=grants)
    assert not r_rst.ok and "anchor_reset" in r_rst.reason

    # Ungranted expert rejected!
    bad_exp = encode_federated_head_evidence(
        torch.randn(64) * 0.1,
        run_id="r1", membership_epoch=1, key=ExpertStateKey(2, 99),
        composer_id=1, base_version=10, snapshot_sequence=5,
        source_step=10, assignment_count=16, total_assignment_count=64,
        codec="bf16",
    ).artifact
    r_exp = check_expert_evidence_intake(bad_exp, pol, current_version=10, grant_registry=grants)
    assert not r_exp.ok and "grant_scope" in r_exp.reason
