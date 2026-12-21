"""Failing-first tests for Item 3: root causes of `guard_grant_mismatch` (before and after restart).

1. Soak s1 (before restart, t=1,206 s): under `grant_record_retention_tokens`, `GrantCitationLedger`
   cited oldest-first so slow fragments cited grants already pruned from etcd -> `guard_retry_grant_record_absent`
   while the checker's cumulative grant store still held those grants -> `guard_grant_mismatch`.
2. Linearizability race in `GrantScopeRegistry.lookup_grant_durable`: `get(completed-grant)` returns
   None while `Complete` commits atomically (deleting `range/` and writing `completed-grant/`), so
   `get(range)` also returns None -> spurious `guard_retry_grant_record_absent` cached for 30 s.
3. Checker retention awareness: when `grant_record_retention_tokens > 0` and a record's
   `guard.grant_newest_pos` proves a cited grant was eligible to be pruned before the round,
   `guard_retry_grant_record_absent` is consistent with etcd pruning (not `guard_grant_mismatch`);
   an unprunable grant still fails as `guard_grant_mismatch`.
4. Soak s0 (after restart, without `recorded_ledger`): `engine.check_intake` checks quarantine
   before grant verification, so a quarantined learner's grant-less offer is refused
   `guard_quarantined_quarantine`, not `guard_retry_grant_id_missing`.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mesh.control import schema as S
from mesh.control import update_guards as UG
from mesh.data import grants as DG
from mesh.guards import grant_citation as GC
from mesh.guards.intake import GrantScopeRegistry
from mesh.participant.backends.synthetic import independent_oracle as IO
from mesh.wire import cbor


def test_grant_citation_cites_freshest_under_retention_and_skips_expired() -> None:
    retention = 2_000_000
    ro = {
        "run_id": "r-s1-retention",
        "update_guards": UG.public_v2_policy(grant_record_retention_tokens=retention),
    }
    led = GC.ledger_for(ro, "p-s1", 1)
    assert led is not None
    # Simulate 80 completed grants of 32,768 tokens each (total 2,621,440 > 2,000,000 retention).
    # Grants 0..18 have schedule_pos <= 622,592 and would already be pruned by etcd!
    for i in range(80):
        led.note_completed(f"g-{i:03d}", 32_768)
    cit = led.cite(12, offer_id="offer-f12-v11")
    assert len(cit.grant_ids) == 1
    cited_idx = int(cit.grant_ids[0].split("-")[1])
    # Must cite a fresh grant (newest first: g-079), NOT the already-pruned oldest grant g-000!
    assert cited_idx >= 60, f"slow fragment cited stale/prunable grant {cit.grant_ids[0]}"


def test_lookup_grant_durable_rechecks_completed_grant_on_concurrent_completion() -> None:
    run_id = "ab" * 16
    gid = "cd" * 16
    pid = "ef" * 16
    part = S.Partition(run_id, "grants")
    cg_key = part.key(S.rest("completed-grant", gid))
    rng_key = part.key(S.rest("range", gid))

    cg_doc = {
        "v": 1,
        "range_id": gid,
        "participant_id": pid,
        "incarnation": 1,
        "tokens": 32_768,
        "visit_interval": {"kind": "canon_range", "block_indices": [0, 1]},
        "completed_unix_ms": 1_700_000_000_000,
        "schedule_pos": 32_768,
        "shard_id": 0,
    }
    cg_bytes = DG.COMPLETED_GRANT_RECORD.encode(cg_doc)

    class _RacingStore:
        def __init__(self) -> None:
            self.cg_calls = 0

        def get(self, key: str):
            if key == cg_key:
                self.cg_calls += 1
                # First lookup happens just before Complete commits; second happens right after!
                if self.cg_calls == 1:
                    return None, 10
                return SimpleNamespace(key=key, value=cg_bytes, mod_revision=11), 11
            if key == rng_key:
                # Complete committed atomically between get(completed-grant) and get(range), deleting range/
                return None, 11
            return None, 11

        def get_prefix(self, prefix: str):
            return [], 11

    reg = GrantScopeRegistry()
    reg.attach_control_store(_RacingStore(), {"run_id": run_id}, tokens_per_step=4096, fragment_ids=[0])
    reg.register_identity_alias(pid, "7")
    res = reg.verify_trunk_grant_ids(
        "7", 0, (gid,), claimed_tokens=32_768, claimed_steps=8, tokens_per_step=4096, require_grant_ids=True,
    )
    assert res.ok, f"concurrent completion race caused spurious refusal: {res.reason}"


def test_checker_retention_pruned_grant_record_absent_helper() -> None:
    retention = 2_000_000
    ug = UG.public_v2_production_calibrated_policy()
    ug["grant_record_retention_tokens"] = retention
    book = IO.IndependentGrantBook(
        records={
            "g-pruned": {"participant_id": "p1", "completed": True, "completed_tokens": 32768, "schedule_pos": 300_000},
            "g-fresh": {"participant_id": "p1", "completed": True, "completed_tokens": 32768, "schedule_pos": 2_500_000},
            "g-newest": {"participant_id": "p1", "completed": True, "completed_tokens": 32768, "schedule_pos": 2_600_000},
        },
        participant_of_node={7: "p1"},
        tokens_per_step=4096,
    )
    rec = SimpleNamespace(stats={"guard.grant_newest_pos": 2_600_000.0, "guard.grant_floor_pos": 1_600_000.0})

    # g-pruned (pos 300_000 < 2_600_000 - 2_000_000 = 600_000) WAS eligible to be pruned by etcd
    assert IO._grant_absent_explained_by_retention(ug, rec, ("g-pruned",), book) is True
    # g-fresh (pos 2_500_000 >= 600_000) was NOT prunable -> must still fail as guard_grant_mismatch!
    assert IO._grant_absent_explained_by_retention(ug, rec, ("g-fresh",), book) is False
    # With retention=0 nothing is prunable
    ug0 = dict(ug, grant_record_retention_tokens=0)
    assert IO._grant_absent_explained_by_retention(ug0, rec, ("g-pruned",), book) is False


def test_checker_no_grant_mismatch_when_quarantined_without_recorded_ledger() -> None:
    ug_off = UG.public_v2_policy(recorded_ledger=False)
    gp_off = IO.IndependentGuardPolicy.from_sealed(ug_off)
    assert gp_off is not None and not gp_off.recorded_ledger
    assert IO._quarantine_preceded_grant_check(gp_off, "guard_quarantined_quarantine") is True

    ug_on = UG.public_v2_policy(recorded_ledger=True)
    gp_on = IO.IndependentGuardPolicy.from_sealed(ug_on)
    assert gp_on is not None and gp_on.recorded_ledger
    # Under recorded_ledger=True, grants are checked at intake BEFORE quarantine in prepare_class_merge!
    assert IO._quarantine_preceded_grant_check(gp_on, "guard_quarantined_quarantine") is False
