"""Failing-first tests for Item 5 (design ruling addendum item 6):
An accepted EMPTY offer (fresh packet all zero on every non-router class, n_used == 0)
must NOT count as an accepted round under `zero_fresh_guarded=True`:
  - earns no reputation recovery (strikes do not decay, throttle/probation does not clear);
  - does not advance the young-identity ramp;
  - holds identically across live `record_commit`, successor `observe_replayed_record`,
    `RecordedGuardLedger`, and `RecordedLedgerIndex` (independent checker);
  - non-empty offers and router_avg offers still count as accepted rounds;
  - without `zero_fresh_guarded`, base behavior is preserved.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from mesh.control import update_guards as UG
from mesh.guards import recorded_ledger as RL
from mesh.guards.engine import TrunkUpdateGuard
from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE


def _record(version: int, contributors: list, *, t_ms: int = 1_700_000_000_000, upto: dict | None = None):
    stats = {"guard.t_ms": float(t_ms)}
    for g, u in (upto or {}).items():
        stats[f"guard.upto.{g}"] = float(u)
    return SimpleNamespace(
        version=version,
        kind=KIND_UPDATE,
        reason="",
        final=False,
        digest="d" * 64,
        contributors=contributors,
        stats=stats,
    )


def _empty_row(node_id: int, offer_id: str):
    return SimpleNamespace(
        node_id=node_id,
        incarnation=1,
        offer_id=offer_id,
        disposition=ACCEPTED,
        per_class={
            "avg": {"g_norm": 0.5, "e_norm": 0.1, "n_used": 0.0, "s_debt": 0.5},
            "rda": {"g_norm": 0.5, "e_norm": 0.1, "n_used": 0.0, "s_debt": 0.5},
        },
    )


def _nonempty_row(node_id: int, offer_id: str):
    return SimpleNamespace(
        node_id=node_id,
        incarnation=1,
        offer_id=offer_id,
        disposition=ACCEPTED,
        per_class={
            "avg": {"g_norm": 0.5, "e_norm": 0.1, "n_used": 0.45, "s_debt": 0.0},
            "rda": {"g_norm": 0.5, "e_norm": 0.1, "n_used": 0.35, "s_debt": 0.0},
        },
    )


def _router_row(node_id: int, offer_id: str):
    return SimpleNamespace(
        node_id=node_id,
        incarnation=1,
        offer_id=offer_id,
        disposition=ACCEPTED,
        per_class={"router_avg": {"g_norm": 1.0, "e_norm": 0.0, "n_used": 0.0, "s_debt": 0.0}},
    )


def _reject_row(node_id: int, offer_id: str):
    return SimpleNamespace(
        node_id=node_id,
        incarnation=1,
        offer_id=offer_id,
        disposition="rejected:guard_norm_outlier",
        per_class={"avg": {"g_norm": 50.0, "e_norm": 0.0, "n_used": 0.0, "s_debt": 0.0}},
    )


def test_accepted_empty_offer_does_not_advance_ramp_or_restore_standing() -> None:
    pol_dict = UG.public_v2_production_calibrated_policy()
    assert pol_dict["zero_fresh_guarded"] is True
    assert pol_dict["recorded_ledger"] is True

    guard = TrunkUpdateGuard.from_run_object({"update_guards": pol_dict})
    assert guard is not None
    successor = TrunkUpdateGuard.from_run_object({"update_guards": pol_dict})
    assert successor is not None

    # Give node 42 three strikes (throttled: weight_scale == 0.5)
    recs_f0 = []
    t0 = int(time.time() * 1000)
    for v in range(1, 4):
        rec = _record(v, [_reject_row(42, f"bad-{v}"), _nonempty_row(99, f"honest-{v}")], t_ms=t0 + v * 1000)
        guard.record_commit(0, rec)
        successor.observe_replayed_record(0, rec)
        recs_f0.append(rec)

    assert guard.reputation.status("42").action == "throttle"
    assert guard.ledger_read(0, 4, "42").action == "throttle"
    assert guard.young_ramp.accepted_rounds("42") == 0
    assert guard.ledger_read(0, 4, "42").ramp_rounds == 0

    # Now node 42 submits 6 accepted EMPTY offers (n_used == 0.0 on all classes) across versions 4..9
    for v in range(4, 10):
        rec = _record(v, [_empty_row(42, f"empty-{v}"), _nonempty_row(99, f"honest-{v}")], t_ms=t0 + v * 1000, upto={0: v - 1})
        guard.record_commit(0, rec)
        successor.observe_replayed_record(0, rec)
        recs_f0.append(rec)

    # Empty offers MUST NOT advance ramp or decay strikes in live guard, successor, recorded ledger, or checker!
    assert guard.young_ramp.accepted_rounds("42") == 0, "empty offers wrongly advanced young_ramp"
    assert successor.young_ramp.accepted_rounds("42") == 0, "empty offers wrongly advanced successor young_ramp"
    assert guard.reputation.status("42").action == "throttle", "empty offers wrongly cleared throttle"
    assert successor.reputation.status("42").action == "throttle"

    rd_live = guard.ledger_read(0, 10, "42")
    assert rd_live.ramp_rounds == 0, f"recorded ledger ramp advanced on empty offers: {rd_live}"
    assert rd_live.action == "throttle", f"recorded ledger cleared throttle on empty offers: {rd_live}"

    # Checker RecordedLedgerIndex must agree identically
    rec10 = _record(10, [_nonempty_row(99, "honest-10")], t_ms=t0 + 10_000, upto={0: 9})
    recs_f0.append(rec10)
    idx = RL.RecordedLedgerIndex(guard.policy, {0: recs_f0})
    rd_chk = idx.read(0, 10, 42)
    assert rd_chk.ramp_rounds == 0 and rd_chk.action == "throttle", rd_chk

    # Non-empty offers DO advance ramp (node 99 had 9 non-empty rounds) and router offers DO advance ramp
    assert guard.ledger_read(0, 10, "99").ramp_rounds >= 9
    rec_r = _record(1, [_router_row(55, "router-1")], t_ms=t0 + 11_000)
    guard.record_commit(23, rec_r)
    assert guard.young_ramp.accepted_rounds("55") == 1
    assert guard.ledger_read(23, 2, "55").ramp_rounds == 1


def test_without_zero_fresh_guarded_base_behavior_unchanged() -> None:
    pol_dict = UG.public_v2_policy(recorded_ledger=True)
    assert not pol_dict.get("zero_fresh_guarded", False)
    guard = TrunkUpdateGuard.from_run_object({"update_guards": pol_dict})
    assert guard is not None
    rec = _record(1, [_empty_row(42, "empty-1")], t_ms=1_700_000_001_000)
    guard.record_commit(0, rec)
    assert guard.young_ramp.accepted_rounds("42") == 1
    assert guard.ledger_read(0, 2, "42").ramp_rounds == 1
