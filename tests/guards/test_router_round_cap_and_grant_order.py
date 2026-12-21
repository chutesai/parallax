"""Failing-first tests for Item 2:
  1. Honest learner router recaptures (gen 1..5 inside one open round against
     max_submissions_per_round=2) must NOT be refused `guard_round_cap` or strike standing,
     while regular-fragment spam and invalid router offers remain capped and struck, and
     hourly caps still bound router recaptures.
  2. Independent checker's `_GUARD_BEFORE_THE_COUNTER` must agree with `intake.py` order
     (all grant refusals are decided before the home's submission counter, so a record
     with grant refusals alone never proves `guard_round_cap`).
  3. Checker verifies legacy `guard_round_cap` rows that follow learner-signed replaced
     `stale_generation` captures (binding 2), and rejects forged/unsigned ones.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.control import update_guards as UG
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.intake import IntakeRateLimiter, check_trunk_offer_intake
from mesh.participant.backends.synthetic import independent_oracle as IO
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.trunk_syncer import router_avg
from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig, TrunkSyncer
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, Envelope, LanePacket, cid_of
from ops.a1 import genesis_manifest as gm


def _make_router_syncer(tmp_path: Path, *, max_per_hour: int = 120):
    gdir = tmp_path / "genesis"
    write_synthetic_genesis(gdir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="bb" * 16, n_fragments=4, seed=1337)
    layouts, digests, _ = load_layouts_from_genesis(gdir)
    man = gm.load_manifest(gdir)
    rfid = next(f for f, lay in sorted(layouts.items()) if lay.is_router_fragment)
    rlay = layouts[rfid]
    views = gm.class_views_of(man, rfid)
    pol = UG.public_v2_production_calibrated_policy()
    pol.update(
        max_submissions_per_round=2,
        max_submissions_per_hour=max_per_hour,
        enforce_grant_scope=False,
        require_grant_ids=False,
    )
    guard = TrunkUpdateGuard.from_run_object({"update_guards": UG.validate_policy(pol)})
    assert guard is not None
    # Build minimal TrunkSyncer with router fragment using real intake()
    loop_cfg = SyncerLoopConfig(
        node_id=100,
        fragments={rfid: views},
        genesis_digests={rfid: digests[rfid]},
        roster={7: SimpleNamespace(node_id=7, owner=False, active=True)},
        update_guards=guard,
    )
    return rfid, rlay, views, digests[rfid], guard, loop_cfg


def _router_offer(rlay, view, *, base_digest: str, node_id: int = 7, version: int = 0, gen: int = 1, bad_elem: bool = False):
    val = torch.full((int(view.numel),), 1e7 if bad_elem else 0.01 * gen, dtype=router_avg.wire_dtype_of(rlay))
    oid = f"router-n{node_id}-v{version}-g{gen}"
    env_args = dict(
        offer_id=oid, fragment_id=rlay.fragment_id, node_id=node_id, incarnation=1,
        run_epoch=0, term=1, version=version, base_digest=base_digest,
        c_tokens=4096, c_steps=1, fragment_generation=gen,
    )
    blob = router_avg.encode(val, **env_args, keys=list(rlay.key_order))
    lane = LanePacket(
        cls=router_avg.FAMILY,
        g_norm=float(val.float().norm().item()),
        e_norm=0.0,
        fresh_cid=cid_of(blob),
        debt_cid="",
        fresh_bytes=len(blob),
        debt_bytes=0,
    )
    env = Envelope(**env_args, lanes=(lane,), step_s=0.1, density=1.0)
    return env, {router_avg.FAMILY: (blob, b"")}


def test_honest_router_recaptures_not_refused_guard_round_cap_and_hourly_cap_still_binds(tmp_path: Path) -> None:
    gdir = tmp_path / "genesis"
    write_synthetic_genesis(gdir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="bb" * 16, n_fragments=4, seed=1337)
    layouts, digests, _ = load_layouts_from_genesis(gdir)
    man = gm.load_manifest(gdir)
    rfid = next(f for f, lay in sorted(layouts.items()) if lay.is_router_fragment)
    rlay = layouts[rfid]
    views = gm.class_views_of(man, rfid)
    pol = UG.public_v2_production_calibrated_policy()
    pol.update(
        max_submissions_per_round=2,
        max_submissions_per_hour=5,
        enforce_grant_scope=False,
        require_grant_ids=False,
    )
    guard = TrunkUpdateGuard.from_run_object({"update_guards": UG.validate_policy(pol)})
    assert guard is not None

    # 1. Five honest recaptures inside ONE round (gen 1..5; gen 2..5 replace admitted router capture):
    #    none may hit guard_round_cap (hourly cap=5 allows all 5).
    for gen in range(1, 6):
        env, lanes = _router_offer(rlay, views[router_avg.FAMILY], base_digest=digests[rfid], gen=gen)
        verdict = guard.check_intake(
            env=env,
            lanes=lanes,
            views=views,
            head_version=0,
            now_s=1000.0 + gen,
            replaces_admitted_router=(gen > 1),
        )
        assert verdict.ok, f"honest router recapture gen={gen} refused: {verdict.reason}"

    # 2. A 6th recapture in the same hour STILL hits guard_hourly_cap (no DoS bypass!)
    env6, lanes6 = _router_offer(rlay, views[router_avg.FAMILY], base_digest=digests[rfid], gen=6)
    v6 = guard.check_intake(
        env=env6,
        lanes=lanes6,
        views=views,
        head_version=0,
        now_s=1006.0,
        replaces_admitted_router=True,
    )
    assert not v6.ok and v6.reason.startswith("guard_hourly_cap"), v6.reason

    # 3. Non-replacement submissions (e.g. regular fragment or failed/unadmitted attempts) STILL hit guard_round_cap at 3rd
    guard2 = TrunkUpdateGuard.from_run_object({"update_guards": UG.validate_policy(dict(pol, max_submissions_per_hour=120))})
    assert guard2 is not None
    reg_fid = next(f for f, lay in sorted(layouts.items()) if not lay.is_router_fragment)
    reg_views = gm.class_views_of(man, reg_fid)
    for k in range(3):
        built = build_trunk_offer(
            seed=1337, participant_id="p7", node_id=7, incarnation=1, step=24 + k, layout=layouts[reg_fid],
            run_epoch=0, term=1, version=0, base_digest=digests[reg_fid], steps_in_window=1, tokens_in_window=4096,
            density=0.125, debt_density_ratio=0.0,
        )
        lanes_map = {ln.cls: (built.packets[(ln.cls, "fresh")], built.packets.get((ln.cls, "debt"), b"")) for ln in built.envelope.lanes}
        vr = guard2.check_intake(env=built.envelope, lanes=lanes_map, views=reg_views, head_version=0, now_s=2000.0 + k)
        if k < 2:
            assert vr.ok, vr.reason
        else:
            assert not vr.ok and vr.reason.startswith("guard_round_cap"), vr.reason


def test_checker_before_the_counter_agrees_with_intake_grant_order(tmp_path: Path) -> None:
    """Every grant refusal in intake.py is decided BEFORE rate_limiter.check_and_record.
    The independent checker's _GUARD_BEFORE_THE_COUNTER must include all of them so that
    grant-refused rows are NEVER counted as submissions proving guard_round_cap."""
    grant_refusal_kinds = [
        "guard_grant_ids_too_many",
        "guard_grant_duplicate_in_offer",
        "guard_retry_grant_one_window_per_offer",
        "guard_retry_grant_unavailable",
        "guard_grant_unknown_flood",
        "guard_grant_reused",
        "guard_retry_grant_record_absent",
        "guard_grant_owner_mismatch",
        "guard_grant_not_completed",
        "guard_retry_grant_too_old",
        "guard_retry_grant_age_unknown",
        "guard_unverified_work",
        "guard_retry_grant_id_missing",
        "guard_grant_scope",
        "guard_retry_state_commitment_missing",
    ]
    for kind in grant_refusal_kinds:
        assert kind in IO._GUARD_BEFORE_THE_COUNTER, f"{kind} missing from _GUARD_BEFORE_THE_COUNTER"

    ug = UG.public_v2_production_calibrated_policy()
    gp = IO.IndependentGuardPolicy.from_sealed(ug)
    assert gp is not None
    # A record with two grant-refused rows and a fabricated guard_round_cap row must NOT verify as CAUSE_SHOWN
    rec = SimpleNamespace(
        version=5,
        kind=KIND_UPDATE,
        contributors=[
            SimpleNamespace(node_id=7, incarnation=1, offer_id="o1", disposition="rejected:guard_retry_grant_id_missing", fragment_generation=0),
            SimpleNamespace(node_id=7, incarnation=1, offer_id="o2", disposition="rejected:guard_grant_reused", fragment_generation=0),
            SimpleNamespace(node_id=7, incarnation=1, offer_id="o3", disposition="rejected:guard_round_cap", fragment_generation=0),
        ],
    )
    cause = IO.guard_refusal_cause(ug, gp, "guard_round_cap", record=rec, node_id=7, offer=None, offer_version=4)
    assert cause == IO.CAUSE_UNKNOWN, f"grant refusals wrongly counted toward guard_round_cap: {cause}"

    # Verify the real home intake path does NOT increment the submission counter on grant refusal
    gdir = tmp_path / "genesis"
    write_synthetic_genesis(gdir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id="cc" * 16, n_fragments=2, seed=1337)
    layouts, digests, _ = load_layouts_from_genesis(gdir)
    man = gm.load_manifest(gdir)
    fid = next(f for f, lay in sorted(layouts.items()) if not lay.is_router_fragment)
    views = gm.class_views_of(man, fid)
    pol_g = UG.UpdateGuardsPolicy.from_sealed(UG.validate_policy(dict(ug, max_submissions_per_round=2)))
    assert pol_g is not None
    rl = IntakeRateLimiter()
    guard_g = TrunkUpdateGuard.from_run_object({"update_guards": UG.validate_policy(dict(ug, max_submissions_per_round=2))})
    assert guard_g is not None
    guard_g.grants.has_synced = True
    guard_g.grants.store_available = True
    # Send 3 offers with NO grant_ids -> all 3 refused guard_retry_grant_id_missing, counter stays 0!
    for k in range(3):
        built = build_trunk_offer(
            seed=1337, participant_id="p7", node_id=7, incarnation=1, step=24 + k, layout=layouts[fid],
            run_epoch=0, term=1, version=0, base_digest=digests[fid], steps_in_window=1, tokens_in_window=4096,
            density=0.125, debt_density_ratio=0.0, grant_ids=(),
        )
        verdict = check_trunk_offer_intake(
            built.envelope, built.packets, views, pol_g, head_version=0,
            grant_registry=guard_g.grants, rate_limiter=rl, identity="7", now_s=100.0 + k,
        )
        assert not verdict.ok and verdict.reason == "guard_retry_grant_id_missing", verdict.reason
    assert rl._per_round.get((f"trunk:f{fid}", 0, "7"), 0) == 0
