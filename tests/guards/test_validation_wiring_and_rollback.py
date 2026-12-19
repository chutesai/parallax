"""Failing-first tests for Item 7: wired validation callers (redundant assignment +
held-out loss probe reference stub) and exact rollback-via-ledger-replay spec.
"""
from __future__ import annotations

import numpy as np
import pytest

from mesh.control.update_guards import default_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.guards.ledger import (
    ContributionLedgerStore,
    LedgerEntry,
    RoundContributionLedger,
    plan_replay_rollback,
    rollback_replay_cost,
)
from mesh.guards.loss_probe import LossProbeReferenceStub


def test_redundant_assignment_wired_into_trunk_guard_behind_sealed_block() -> None:
    # Mode 'off': never duplicates grants
    g_off = TrunkUpdateGuard.from_run_object({"update_guards": default_policy(math_validation_mode="off")})
    assert g_off is not None
    assert not any(g_off.should_duplicate_grant(f"grant-{i}") for i in range(100))

    # Mode 'redundant_assignment' at q=0.20: samples ~20% with non-hardcoded secret
    pol = default_policy(
        math_validation_mode="redundant_assignment",
        redundant_assign_rate_ppm=200_000,  # 20%
        redundant_min_cosine_ppm=850_000,
        redundant_max_rel_l2_ppm=500_000,
    )
    g1 = TrunkUpdateGuard.from_run_object({"update_guards": pol})
    g2 = TrunkUpdateGuard.from_run_object({"update_guards": pol})
    assert g1 is not None and g2 is not None
    picks1 = [g1.should_duplicate_grant(f"grant-{i}") for i in range(500)]
    picks2 = [g2.should_duplicate_grant(f"grant-{i}") for i in range(500)]
    assert 60 <= sum(picks1) <= 150, f"Unexpected duplicate rate: {sum(picks1)}/500"
    assert picks1 != picks2, "Redundant sampling secret must NOT be hardcoded!"

    # Observe two honest learners (Mac bf16 vs CUDA fp32) -> agree, escrow releases
    rng = np.random.default_rng(7)
    d = 4096
    pos = np.sort(rng.choice(d, size=512, replace=False)).astype(np.int64)
    v_hon = rng.normal(0.0, 0.01, size=512).astype(np.float32)
    g1.escrow.deposit("h1", round_id=1, grant_id="g-ok", credit=100.0)
    g1.escrow.deposit("h2", round_id=1, grant_id="g-ok", credit=100.0)
    assert g1.observe_redundant_offer(grant_id="g-ok", identity="h1", pos=pos, vals=v_hon, numel=d, round_id=1) is None
    res_ok = g1.observe_redundant_offer(
        grant_id="g-ok", identity="h2", pos=pos, vals=v_hon + rng.normal(0.0, 5e-4, size=512).astype(np.float32), numel=d, round_id=1
    )
    assert res_ok is not None and res_ok.agreed

    # Observe honest vs cheater on same duplicated grant -> disagreement recorded, NEVER auto-revokes on 1 event
    g1.escrow.deposit("h1", round_id=2, grant_id="g-bad", credit=50.0)
    g1.escrow.deposit("cheater", round_id=2, grant_id="g-bad", credit=50.0)
    assert g1.observe_redundant_offer(grant_id="g-bad", identity="h1", pos=pos, vals=v_hon, numel=d, round_id=2) is None
    res_bad = g1.observe_redundant_offer(
        grant_id="g-bad", identity="cheater", pos=pos, vals=-v_hon, numel=d, round_id=2
    )
    assert res_bad is not None and not res_bad.agreed
    assert not g1.reputation.status("cheater").revoke_recommended


def test_loss_probe_reference_stub_and_exact_ledger_replay_rollback_plan() -> None:
    # Build 3 rounds of ledger where 'bad-node' first contributed in version 11
    store = ContributionLedgerStore(max_retained_rounds=64)
    for ver, ids in ((10, ["h1", "h2", "h3"]), (11, ["h1", "h2", "bad-node"]), (12, ["h1", "h3"])):
        store.record_round(
            RoundContributionLedger(
                fragment_id=0,
                version=ver,
                cls="rda",
                base_digest=f"d{ver-1}",
                merged_digest=f"d{ver}",
                entries=[
                    LedgerEntry(
                        identity=ident,
                        offer_id=f"o-v{ver}-{ident}",
                        weight=1.0,
                        clip_scale=1.0,
                        fresh_cid=f"fc-{ver}-{ident}",
                        debt_cid="",
                        nbytes=8_750_000,
                    )
                    for ident in ids
                ],
            )
        )

    plan = plan_replay_rollback(
        store,
        fragment_id=0,
        cls="rda",
        exclude_identities={"bad-node"},
        current_version=12,
    )
    # Must roll back to version 10 (last clean version BEFORE bad-node's first contribution in v11)
    # and replay honest offers from v11 (h1, h2) and v12 (h1, h3)!
    assert plan.rollback_to_version == 10
    assert plan.rollback_base_digest == "d10"
    assert plan.rounds_to_replay == (11, 12)
    assert plan.honest_offers_by_version[11] == ("o-v11-h1", "o-v11-h2")
    assert plan.honest_offers_by_version[12] == ("o-v12-h1", "o-v12-h3")
    assert plan.excluded_offers_by_version[11] == ("o-v11-bad-node",)

    cost = rollback_replay_cost(rounds_to_replay=len(plan.rounds_to_replay), cohort_size=256)
    assert cost["exact_for_nonlinear_rda_and_momentum"] is True
    assert cost["linear_unmerge_exact_only_for_linear_mean"] is True

    # LossProbeReferenceStub wired into TrunkUpdateGuard
    guard = TrunkUpdateGuard.from_run_object(
        {"update_guards": default_policy(loss_probe_max_regression_ppm=20_000)}
    )
    assert guard is not None
    stub = LossProbeReferenceStub(
        max_regression=guard.policy.loss_probe_max_regression,
        eval_subset_loss=lambda subset: 2.50 if "bad-node" in subset else 1.98,
    )
    guard.attach_loss_probe_stub(stub)
    res = guard.run_loss_probe_for_round(
        fragment_id=0, version=11, cls="rda",
        identities=["h1", "h2", "bad-node"], loss_before=2.00,
    )
    assert res is not None and res.regression_detected
    assert res.blamed_identities == ("bad-node",)
    assert res.rolled_back is True
