"""Failing-first tests for Item 1: cohort & owner key pinning, relay cohort promotion,
capture freshness guard, and owner-side lag-k staleness decay."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest


def test_compute_pinned_keys_includes_owned_and_cohort_keys():
    from mesh.runtime.expert_sync_scale import (
        compute_pinned_keys_for_learner,
        hash_sample_cohort_member,
    )

    # 2 layers x 32 experts; composer 7 owns experts where eid % 64 == 7 (wait: physical_owner)
    rt0 = SimpleNamespace(
        n_experts=32,
        base_versions=[4] * 32,
        state=SimpleNamespace(owned_lids={2, 5}),
    )
    rt1 = SimpleNamespace(
        n_experts=32,
        base_versions=[6] * 32,
        state=SimpleNamespace(owned_lids={9}),
    )
    coord = SimpleNamespace(runtimes=[rt0, rt1], composer_id=7, world_size=64)

    pinned = compute_pinned_keys_for_learner(
        coord,
        composer_id=7,
        world_size=64,
        sample_k=16,
        fleet_size=64,
    )
    # All locally owned experts MUST be pinned regardless of token routing counts.
    assert "moe0.expert2" in pinned
    assert "moe0.expert5" in pinned
    assert "moe1.expert9" in pinned

    # Every cold expert where composer 7 is in cohort for local_v or local_v + 1 MUST be pinned.
    for r_idx, rt in enumerate((rt0, rt1)):
        for eid in range(rt.n_experts):
            lv = rt.base_versions[eid]
            in_cur = hash_sample_cohort_member(
                layer_ordinal=r_idx,
                expert_id=eid,
                base_version=lv,
                composer_id=7,
                owner_id=eid % 64,
                sample_k=16,
                fleet_size=64,
            )
            in_next = hash_sample_cohort_member(
                layer_ordinal=r_idx,
                expert_id=eid,
                base_version=lv + 1,
                composer_id=7,
                owner_id=eid % 64,
                sample_k=16,
                fleet_size=64,
            )
            wk = f"moe{r_idx}.expert{eid}"
            if in_cur or in_next:
                assert wk in pinned, f"cohort key {wk} was not pinned"


def test_select_sync_plan_keys_promotes_relay_current_cohort_and_owned():
    from mesh.runtime.expert_sync_scale import (
        hash_sample_cohort_member,
        select_sync_plan_keys,
    )

    # Cold experts held at v=4, relay is at v=6 (within W=4 epoch [4..7], normally deferred).
    slot_versions = {f"moe0.expert{e}": 6 for e in range(96)}
    have_map = {f"moe0.expert{e}": (4, "csum4") for e in range(96)}

    composer_id = 13
    fleet_size = 512
    sample_k = 16

    keys, deferred = select_sync_plan_keys(
        slot_versions,
        have_map,
        want_all=True,
        priority_keys=frozenset(),  # all 96 experts are cold (0 routed priority)
        max_staleness_versions=4,
        composer_id=composer_id,
        sample_k=sample_k,
        fleet_size=fleet_size,
        owner_of=lambda _l, e: e % 8,
    )
    selected_set = set(keys)

    expected_promoted = set()
    for e in range(96):
        owner_id = e % 8
        if owner_id == composer_id or hash_sample_cohort_member(
            layer_ordinal=0,
            expert_id=e,
            base_version=6,
            composer_id=composer_id,
            owner_id=owner_id,
            sample_k=sample_k,
            fleet_size=fleet_size,
        ):
            expected_promoted.add(f"moe0.expert{e}")

    assert expected_promoted.issubset(selected_set)
    # Non-cohort cold keys must still be deferred!
    assert deferred == 96 - len(expected_promoted)
    assert deferred > 80  # at k=16, N=512, ~97% of cold keys stay deferred


def test_adapter_after_optimizer_step_wires_set_pinned_keys():
    from mesh.runtime.legacy_expert_binding import SparkLegacyExpertAdapter
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

    sealed_cfg = scale_1k_expert_lane_config(
        routed_sync=True,
        routed_top_fraction=0.25,
        sample_k=16,
        sample_fleet_size=128,
    )

    # Expert 0..3 hot (high tokens); expert 15 owned (0 tokens); some others sampled (0 tokens).
    counts = [100, 90, 80, 70] + [0] * 12
    rt0 = SimpleNamespace(
        n_experts=16,
        base_versions=[4] * 16,
        scale_versions=[0] * 16,
        total_assignment_counts=counts,
        config=SimpleNamespace(adapter_scaling="rslora"),
        state=SimpleNamespace(owned_lids={15}, device=SimpleNamespace(type="cpu")),
    )
    coord = SimpleNamespace(runtimes=[rt0], composer_id=5, world_size=128)
    bridge = SimpleNamespace(
        coordinator=coord,
        run_id="r1",
        membership_epoch=0,
        composer_id=5,
        world_size=128,
        active_roster=lambda: ({}, {}),
        prepare_artifact=lambda *a, **kw: None,
        apply_receiver_state=lambda *a, **kw: None,
        is_ready=lambda *a, **kw: True,
    )
    bindings = SimpleNamespace(
        model=object(),
        state_objects={"bridge": bridge, "coordinator": coord},
        refresh_synced=lambda _r, _e: None,
    )

    adapter = SparkLegacyExpertAdapter(
        bindings,
        endpoint="127.0.0.1:9999",
        run_id="r1",
        composer_id=5,
        node_id=5,
        world_size=128,
        expert_lane_config=sealed_cfg,
    )

    recorded_routed: list[set[str]] = []

    class _FakeMesh:
        def set_routed_experts(self, keys):
            recorded_routed.append(set(keys))

    real_ctrl = adapter.controller
    try:
        adapter.mesh = _FakeMesh()
        adapter._connected = True
        adapter.controller = SimpleNamespace(
            on_step_completed=lambda _s: None,
            poll=lambda completed_step=0: {},
        )

        adapter.after_optimizer_step(step=1)
        assert recorded_routed, "set_routed_experts was never called"
        active = recorded_routed[-1]
        # Owned cold expert 15 MUST be pinned and sent as priority despite 0 tokens.
        assert "moe0.expert15" in active
        assert "moe0.expert15" in adapter._routed_tracker._pinned_keys
        # Any cohort key for v=4 or v=5 MUST be pinned as well.
        from mesh.runtime.expert_sync_scale import hash_sample_cohort_member

        for eid in range(16):
            if hash_sample_cohort_member(
                layer_ordinal=0, expert_id=eid, base_version=4,
                composer_id=5, owner_id=eid % 128, sample_k=16, fleet_size=128,
            ) or hash_sample_cohort_member(
                layer_ordinal=0, expert_id=eid, base_version=5,
                composer_id=5, owner_id=eid % 128, sample_k=16, fleet_size=128,
            ):
                assert f"moe0.expert{eid}" in active
    finally:
        real_ctrl.close()


def test_stale_lag_effective_count_decay_and_kill_switch():
    from mesh.runtime.expert_sync_scale import stale_lag_alpha, stale_lag_effective_count
    from mesh.runtime.legacy_expert_profile import (
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    # Default kill switch is OFF (0.0) -> exact no-op.
    assert stale_lag_alpha() == 0.0
    assert stale_lag_effective_count(1000, lag=2) == 1000

    # With sealed policy alpha=0.5 under sqrt_assignment, effective weight scales by (1 + lag)^(-0.5),
    # so effective count scales by (1 + lag)^(-1).
    pol = extract_expert_lane_policy(scale_1k_expert_lane_config(stale_lag_alpha=0.5))
    assert stale_lag_alpha(pol) == pytest.approx(0.5)
    assert stale_lag_effective_count(1000, lag=0, policy=pol) == 1000
    assert stale_lag_effective_count(1000, lag=1, policy=pol) == 500
    assert stale_lag_effective_count(1000, lag=2, policy=pol) == 333
    assert math.sqrt(stale_lag_effective_count(1000, lag=1, policy=pol) / 1000.0) == pytest.approx(
        (1.0 + 1.0) ** -0.5, rel=1e-2
    )
    assert stale_lag_effective_count(0, lag=2, policy=pol) == 0
    assert stale_lag_effective_count(1, lag=2, policy=pol) == 1  # positive count never rounds to 0


def test_cold_expert_cohort_discard_rate_drops_to_zero_with_pinning_and_promotion():
    """End-to-end simulation of 64 learners x 32 cold experts x 8 folds under W=4, k=16.

    Without cohort pinning/promotion, cold experts lag 1..3 versions behind for 3 of 4 folds
    and most sampled evidence is stale. With Item 1 wired (client cohort pinning + relay
    cohort promotion), 100% of sampled evidence lands at lag 0 (0 discarded, 0 repairs).
    """
    from mesh.runtime.expert_sync_scale import (
        hash_sample_cohort_member,
        select_sync_plan_keys,
    )

    n_learners = 64
    n_experts = 32
    sample_k = 16
    w = 4

    def _run_sim(enable_pinning: bool) -> tuple[int, int]:
        owner_v = {f"moe0.expert{e}": 0 for e in range(n_experts)}
        learner_v = [{f"moe0.expert{e}": 0 for e in range(n_experts)} for _ in range(n_learners)]
        accepted_lag0 = 0
        stale_uploads = 0
        for _fold in range(8):
            # 1) Learners sync from relay (all experts are cold: empty routed hot set).
            for cid in range(1, n_learners):
                have_map = {k: (learner_v[cid][k], f"c{learner_v[cid][k]}") for k in owner_v}
                pinned: set[str] = set()
                if enable_pinning:
                    for e in range(n_experts):
                        lv = learner_v[cid][f"moe0.expert{e}"]
                        for dv in (0, 1):
                            if hash_sample_cohort_member(
                                layer_ordinal=0, expert_id=e, base_version=lv + dv,
                                composer_id=cid, owner_id=0, sample_k=sample_k, fleet_size=n_learners,
                            ):
                                pinned.add(f"moe0.expert{e}")
                                break
                keys, _def = select_sync_plan_keys(
                    owner_v,
                    have_map,
                    want_all=True,
                    priority_keys=pinned,
                    max_staleness_versions=w,
                    composer_id=cid if enable_pinning else None,
                    sample_k=sample_k if enable_pinning else 0,
                    fleet_size=n_learners if enable_pinning else 0,
                    owner_of=(lambda _l, _e: 0) if enable_pinning else None,
                )
                for k in keys:
                    learner_v[cid][k] = owner_v[k]

            # 2) Learners compute & upload evidence for their installed version if in cohort(local_v).
            for cid in range(1, n_learners):
                for e in range(n_experts):
                    k = f"moe0.expert{e}"
                    lv = learner_v[cid][k]
                    if hash_sample_cohort_member(
                        layer_ordinal=0, expert_id=e, base_version=lv,
                        composer_id=cid, owner_id=0, sample_k=sample_k, fleet_size=n_learners,
                    ):
                        if lv == owner_v[k]:
                            accepted_lag0 += 1
                        else:
                            stale_uploads += 1

            # 3) Owner folds all experts to v + 1.
            for k in owner_v:
                owner_v[k] += 1
        return accepted_lag0, stale_uploads

    acc_off, stale_off = _run_sim(enable_pinning=False)
    acc_on, stale_on = _run_sim(enable_pinning=True)

    # Without Item 1, >50% of sampled cold evidence is stale against owner_v!
    assert stale_off / max(1, acc_off + stale_off) > 0.50
    # With Item 1, 100% of sampled cold evidence lands at lag 0 (0 stale discards)!
    assert acc_on > 0
    assert stale_on == 0


def test_small_fleet_pins_and_promotes_all_cohort_experts():
    """When fleet_size <= sample_k + 1 (e.g. N=8, sample_k=16), every learner is in
    every expert's cohort, so both client pinning and relay promotion MUST keep
    cold experts current (caught by real-process N=8 scale_1k run)."""
    from mesh.runtime.expert_sync_scale import (
        compute_pinned_keys_for_learner,
        select_sync_plan_keys,
    )

    rt0 = SimpleNamespace(
        n_experts=8,
        base_versions=[1] * 8,
        state=SimpleNamespace(owned_lids=set()),
    )
    coord = SimpleNamespace(runtimes=[rt0], composer_id=3, world_size=8)
    pinned = compute_pinned_keys_for_learner(
        coord,
        composer_id=3,
        world_size=8,
        sample_k=16,
        fleet_size=8,
        owner_of=lambda _l, e: e % 2,
    )
    assert len(pinned) == 8

    slot_versions = {f"moe0.expert{e}": 3 for e in range(8)}
    have_map = {f"moe0.expert{e}": (1, "c1") for e in range(8)}
    keys, deferred = select_sync_plan_keys(
        slot_versions,
        have_map,
        want_all=True,
        priority_keys=frozenset(),
        max_staleness_versions=4,
        composer_id=3,
        sample_k=16,
        fleet_size=8,
        owner_of=lambda _l, e: e % 2,
    )
    assert len(keys) == 8
    assert deferred == 0


def test_controller_suppresses_duplicate_cohort_capture_on_same_base_version():
    """Under sample_k > 0, a non-owner learner must not re-capture stale evidence
    for a (key, base_version) it already uploaded until base_version advances."""
    from mesh.model.federated_relora_async import ExpertStateKey
    from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController
    from mesh.runtime.legacy_expert_profile import (
        DEFAULT_EXPERT_LANE_POLICY,
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    pol_on = extract_expert_lane_policy(
        scale_1k_expert_lane_config(sample_k=16, sample_fleet_size=64)
    )

    ctrl = object.__new__(FederatedReLoRAAsyncController)
    ctrl.composer_id = 5
    ctrl.world_size = 64
    ctrl._metrics = {}
    ctrl._cohort_captured_version = {}
    ctrl._expert_policy = pol_on

    k = ExpertStateKey(0, 2)  # owned by composer 2 != 5
    assert ctrl._should_skip_already_captured_cohort_version(k, base_version=4, owner_id=2) is False
    ctrl._record_cohort_captured_version(k, base_version=4)
    # Same base_version -> suppressed so learner never re-uploads stale v=4 evidence
    assert ctrl._should_skip_already_captured_cohort_version(k, base_version=4, owner_id=2) is True
    # Owner is never suppressed
    assert ctrl._should_skip_already_captured_cohort_version(k, base_version=4, owner_id=5) is False
    # Once relay promotes/delivers v=5, capture immediately resumes
    assert ctrl._should_skip_already_captured_cohort_version(k, base_version=5, owner_id=2) is False

    # Kill switch: with default policy (sample_k=0), never suppresses
    ctrl._expert_policy = DEFAULT_EXPERT_LANE_POLICY
    assert ctrl._should_skip_already_captured_cohort_version(k, base_version=4, owner_id=2) is False


