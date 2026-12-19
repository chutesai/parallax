"""Failing-first tests for routed-expert pull, staleness bound proof, delta-first sync, and download cap (W8)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
)


def _make_frame(
    old_codes: torch.Tensor,
    new_codes: torch.Tensor,
    alphas: torch.Tensor,
    *,
    run_id: str,
    key: ExpertStateKey,
    kind: str,
    base_version: int,
    new_version: int,
    base_checksum: str = "",
) -> tuple[bytes, str]:
    enc = encode_federated_expert_state(
        old_codes,
        new_codes,
        alphas,
        None,
        kind=kind,
        base_version=base_version,
        new_version=new_version,
        scale_version=max(1, new_version),
        contribution_sequences=torch.tensor([new_version], dtype=torch.int64),
    )
    art = ExpertStateArtifact.create(
        run_id=run_id,
        membership_epoch=0,
        key=key,
        kind=kind,
        codec="federated-relora-state-v2",
        base_version=base_version,
        new_version=new_version,
        update_id=f"u-{key.layer_index}-{key.expert_id}-{new_version}",
        source_step=new_version * 32,
        activation_step=new_version * 32 + 1,
        base_checksum=base_checksum,
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=1,
        assignment_revision=1,
    )
    return art.to_bytes(), enc.state_checksum


@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


def test_routed_priority_and_bounded_staleness_window(tmp_dir, monkeypatch):
    """Routed experts stay at lag 0; non-routed experts defer until staleness == W then pull delta."""
    from mesh.runtime.expert_sync_scale import compute_staleness_report

    monkeypatch.setenv("MESH_EVL_PREFER_CONSOLIDATED_DELTA", "1")
    store = BackboneStore(str(tmp_dir / "state.db"))
    log = ExpertVersionLog("run-stale", store, journal=False)
    log.start()
    try:
        n_experts = 8
        n_trits = 2048
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)

        # Initialize all 8 experts at version 1 on both relay and learner.
        fleet_codes: dict[str, torch.Tensor] = {}
        fleet_csum: dict[str, str] = {}
        fleet_ver: dict[str, int] = {}
        learner_codes: dict[str, torch.Tensor] = {}
        learner_csum: dict[str, str] = {}
        learner_ver: dict[str, int] = {}

        for e in range(n_experts):
            key = ExpertStateKey(0, e)
            wk = key.wire_key
            c = torch.zeros(n_trits, dtype=torch.int8)
            c[0::4] = 1
            c[2::4] = -1
            frame, csum = _make_frame(
                c, c, alphas, run_id="run-stale", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            ok, entry, _ = log.append(frame, composer_id=0)
            assert ok and log.wait_applied(entry.lsn, 5.0)
            fleet_codes[wk] = c.clone()
            fleet_csum[wk] = csum
            fleet_ver[wk] = 1
            learner_codes[wk] = c.clone()
            learner_csum[wk] = csum
            learner_ver[wk] = 1

        # Learner routes only experts 0 and 1; staleness window W = 3 for non-routed experts.
        routed = {"moe0.expert0", "moe0.expert1"}
        W = 3
        total_bytes_routed_mode = 0
        total_bytes_sync_all = 0

        # Advance ALL 8 experts through versions 2..7 (6 folds each).
        for step_v in range(2, 8):
            for e in range(n_experts):
                key = ExpertStateKey(0, e)
                wk = key.wire_key
                old = fleet_codes[wk]
                new = old.clone()
                # Flip a few trits deterministically (re-flipping some indices across versions)
                start = ((step_v + e) % 4) * 16
                new[start : start + 16 : 4] = 0
                new[start + 1 : start + 16 : 4] = 1
                frame, csum = _make_frame(
                    old, new, alphas, run_id="run-stale", key=key, kind="patch",
                    base_version=step_v - 1, new_version=step_v, base_checksum=fleet_csum[wk],
                )
                ok, entry, _ = log.append(frame, composer_id=0)
                assert ok and log.wait_applied(entry.lsn, 5.0)
                fleet_codes[wk] = new
                fleet_csum[wk] = csum
                fleet_ver[wk] = step_v
                total_bytes_sync_all += len(frame)

            # Learner syncs with priority_keys=routed and max_staleness_versions=W.
            have = [(wk, learner_ver[wk], learner_csum[wk]) for wk in sorted(learner_ver)]
            items, truncated = log.plan(
                have, want_all=True, jump_patches=True,
                priority_keys=routed, max_staleness_versions=W,
            )
            assert not truncated
            for item in items:
                total_bytes_routed_mode += item.nbytes
                art = ExpertStateArtifact.from_bytes(item.payload)
                dec = decode_federated_expert_state(
                    art.payload,
                    learner_codes[item.wire_key],
                    expected_kind=item.kind,
                    expected_base_version=item.base_version,
                    expected_new_version=item.new_version,
                    expected_state_checksum=item.new_checksum,
                )
                assert item.kind == "patch", "must serve delta patch instead of full keyframe within W"
                learner_codes[item.wire_key] = dec.codes
                learner_ver[item.wire_key] = item.new_version
                learner_csum[item.wire_key] = item.new_checksum

            # PROVE staleness bound holds after EVERY single fold round!
            report = compute_staleness_report(fleet_ver, learner_ver, routed_keys=routed)
            assert report.routed_max_staleness == 0, f"routed expert stale at v={step_v}: {report}"
            assert report.max_staleness < W, f"non-routed expert exceeded staleness bound W={W}: {report}"
            # Verify byte-exact match on every synced routed expert!
            for wk in routed:
                assert torch.equal(learner_codes[wk], fleet_codes[wk])

        # Verify bandwidth reduction vs syncing all 8 experts every single fold!
        assert total_bytes_routed_mode < total_bytes_sync_all
    finally:
        log.close()
        store.close()


def test_download_budget_bounds_per_learner_bytes_per_hour():
    """ExpertDownloadBudget enforces hard configurable byte ceiling per learner."""
    from mesh.runtime.expert_sync_scale import ExpertDownloadBudget

    now = [1000.0]
    budget = ExpertDownloadBudget(max_bytes_per_hour=3600 * 1024, clock=lambda: now[0])  # 1 KiB/s
    # Burst cap starts at configured window allowance (up to burst_seconds=60s -> 60 KiB)
    cap0 = budget.cap_page_bytes(1024 * 1024)
    assert 0 < cap0 <= 60 * 1024
    budget.record_downloaded(cap0)
    # Immediately after exhausting burst, available budget is 0 (throttled)
    assert budget.cap_page_bytes(1024 * 1024) == 0
    # After 10 seconds, 10 KiB refills
    now[0] += 10.0
    assert budget.cap_page_bytes(1024 * 1024) == 10 * 1024
    # Kill switch: 0 disables capping
    uncapped = ExpertDownloadBudget(max_bytes_per_hour=0, clock=lambda: now[0])
    assert uncapped.cap_page_bytes(32 * 1024 * 1024) == 32 * 1024 * 1024


def test_sync_experts_real_grpc_channel_1920_priority_keys(tmp_dir):
    """Real gRPC channel with default 16 KiB metadata limit must accept all 1,920 launch-shape keys."""
    from concurrent import futures
    import grpc

    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
    from mesh.runtime.expert_sync_scale import decode_sync_metadata, encode_sync_metadata

    all_1920 = [f"moe{l}.expert{e}" for l in range(20) for e in range(96)]
    md = encode_sync_metadata(max_staleness_versions=4, priority_keys=all_1920)
    md_bytes = sum(len(k) + len(v) for k, v in md)

    received: dict[str, object] = {}

    class _EchoSyncServicer(pb_grpc.BackboneServicer):
        def SyncExperts(self, request, context):
            w, prio = decode_sync_metadata(context.invocation_metadata())
            received["max_staleness"] = w
            received["priority_keys"] = prio
            yield pb.SyncExpertsResponse(relay_root="ok", root_match=True)
            yield pb.SyncExpertsResponse(done=True, truncated=False, total_bytes=0)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_BackboneServicer_to_server(_EchoSyncServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as ch:
            stub = pb_grpc.BackboneStub(ch)
            stream = stub.SyncExperts(
                pb.SyncExpertsRequest(run_id="run-1920", composer_id=1, root="", want_all=True),
                timeout=5.0,
                metadata=md,
            )
            replies = list(stream)
        assert md_bytes < 2048, f"metadata too large for gRPC header limit: {md_bytes} bytes"
        assert len(replies) == 2
        assert received["max_staleness"] == 4
        assert received["priority_keys"] == set(all_1920)
    finally:
        server.stop(grace=0)


def test_routed_tracker_selects_hot_subset_under_launch_shape_load():
    """At launch shape (65,536 tok/step, top-10 of 96), every expert gets >=1 token;
    RoutedExpertTracker must select the hot token-mass subset rather than all 1,920 keys."""
    from types import SimpleNamespace
    from mesh.runtime.expert_sync_scale import RoutedExpertTracker

    # Build a 20-layer, 96-expert coordinator where every expert gets >0 tokens,
    # with Zipfian skew (expert 0 hottest, expert 95 coldest).
    ranks = torch.arange(1, 97, dtype=torch.float64)
    weights = 1.0 / (ranks ** 1.1)
    weights = weights / weights.sum()
    per_step_counts = torch.clamp((weights * 655360.0).round().to(torch.int64), min=1)

    runtimes = [
        SimpleNamespace(
            n_experts=96,
            assignment_counts=per_step_counts.clone(),
            total_assignment_counts=per_step_counts.clone(),
        )
        for _ in range(20)
    ]
    coord = SimpleNamespace(runtimes=runtimes)
    tracker = RoutedExpertTracker(window_steps=4, top_fraction=0.25)
    for step in range(1, 5):
        for rt in runtimes:
            rt.assignment_counts = per_step_counts * step
            rt.total_assignment_counts = per_step_counts * step
        tracker.record_from_coordinator(coord, step=step)

    active = tracker.active_wire_keys(step=4)
    # Must NOT return all 1,920 experts; must select top 25% (24 per layer = 480).
    assert len(active) == 20 * 24, f"expected 480 hot routed keys, got {len(active)}"
    # Top experts (expert0..expert23) in layer 0 must be selected; coldest (expert95) deferred.
    assert "moe0.expert0" in active
    assert "moe0.expert23" in active
    assert "moe0.expert95" not in active
    stats = tracker.routing_stats(step=4)
    assert stats["touched_keys"] == 1920
    assert stats["hot_keys"] == 480
    assert stats["hot_token_mass_fraction"] > 0.50


def test_download_budget_carries_debt_no_keyframe_overshoot():
    """Downloading a 5.87 MB keyframe under a 1 MB/s cap must carry debt so rate never overshoots 5x."""
    from mesh.runtime.expert_sync_scale import ExpertDownloadBudget

    now = [1000.0]
    budget = ExpertDownloadBudget(
        max_bytes_per_hour=3600 * 1_000_000,  # 1 MB/s
        burst_seconds=1.0,
        clock=lambda: now[0],
    )
    keyframe_bytes = 5_872_800
    # Simulate 60 seconds of pulling keyframes whenever cap_page_bytes > 0.
    total_downloaded = 0
    for _sec in range(60):
        cap = budget.cap_page_bytes(32 * 1024 * 1024)
        if cap > 0:
            budget.record_downloaded(keyframe_bytes)
            total_downloaded += keyframe_bytes
        now[0] += 1.0

    # At 1 MB/s over 60 s = 60 MB allowed (+ at most 1 in-flight keyframe = ~66 MB).
    # Without debt carry, it would download 60 * 5.87 MB = 352 MB (5.87x overshoot!).
    assert total_downloaded <= 66 * 1024 * 1024, (
        f"download cap overshot badly: downloaded {total_downloaded} B in 60s at 1 MB/s cap"
    )
    assert budget.debt_bytes >= 0


def test_time_bounded_staleness_flushes_slow_deferred_expert(tmp_dir, monkeypatch):
    """A non-routed expert deferred by W must still be served once max_staleness_seconds elapses."""
    import time

    store = BackboneStore(str(tmp_dir / "timestale.db"))
    log = ExpertVersionLog("run-timestale", store, journal=False)
    log.start()
    try:
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        c1 = torch.zeros(1024, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-timestale", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, e1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(e1.lsn, 5.0)

        c2 = c1.clone()
        c2[16:32:4] = -1
        f2, cs2 = _make_frame(
            c1, c2, alphas, run_id="run-timestale", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        ok, e2, _ = log.append(f2, composer_id=0)
        assert ok and log.wait_applied(e2.lsn, 5.0)

        # Immediately: lag=1 < W=4 and age < 60s -> deferred.
        items_now, _ = log.plan(
            [(wk, 1, cs1)], want_all=True, jump_patches=True,
            priority_keys=set(), max_staleness_versions=4, max_staleness_seconds=60.0,
        )
        assert items_now == []

        # Backdate slot.updated_at by 120s -> exceeds 60s time bound -> MUST serve now!
        with log._lock:
            log._slots[wk].updated_at = time.time() - 120.0
        items_aged, _ = log.plan(
            [(wk, 1, cs1)], want_all=True, jump_patches=True,
            priority_keys=set(), max_staleness_versions=4, max_staleness_seconds=60.0,
        )
        assert len(items_aged) == 1 and items_aged[0].wire_key == wk
    finally:
        log.close()
        store.close()


def test_time_staleness_bound_not_reset_by_subsequent_folds():
    """Review finding 4: folds every 1,799s at W=4, T=1,800s must NOT delay flush to 5,400s.

    The time bound must measure real time since the oldest version the learner missed
    (held_v + 1), NOT the newest fold timestamp.
    """
    from mesh.runtime.expert_sync_scale import select_sync_plan_keys

    wk = "moe0.expert7"
    have_map = {wk: (4, "csum4")}
    # Folds land at t=1000 (v5), t=2799 (v6), t=4598 (v7) — 1799s apart.
    v_ts = {wk: {4: 0.0, 5: 1000.0, 6: 2799.0}}
    slot_versions = {wk: 6}
    slot_updated = {wk: 2799.0}

    # At t=2799 (1799s since v5 missed): still < 1800s -> deferred.
    keys_before, def_before = select_sync_plan_keys(
        slot_versions,
        have_map,
        want_all=True,
        priority_keys=set(),
        max_staleness_versions=4,
        slot_updated_at=slot_updated,
        version_timestamps=v_ts,
        now=2799.0,
        max_staleness_seconds=1800.0,
    )
    assert keys_before == [] and def_before == 1

    # At t=2800 (1800s since v5 missed, only 1s since v6): MUST flush immediately!
    keys_at_t, def_at_t = select_sync_plan_keys(
        slot_versions,
        have_map,
        want_all=True,
        priority_keys=set(),
        max_staleness_versions=4,
        slot_updated_at=slot_updated,
        version_timestamps=v_ts,
        now=2800.0,
        max_staleness_seconds=1800.0,
    )
    assert keys_at_t == [wk] and def_at_t == 0


def test_evl_tracks_per_version_timestamps_so_new_folds_do_not_reset_time_bound(tmp_dir):
    """Real ExpertVersionLog tracks oldest missed version timestamp across multiple folds."""
    import time

    store = BackboneStore(str(tmp_dir / "vts.db"))
    log = ExpertVersionLog("run-vts", store, journal=False)
    log.start()
    try:
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
        key = ExpertStateKey(0, 2)
        wk = key.wire_key
        c4 = torch.zeros(1024, dtype=torch.int8)
        c4[0::4] = 1
        f4, cs4 = _make_frame(
            c4, c4, alphas, run_id="run-vts", key=key, kind="keyframe",
            base_version=-1, new_version=4,
        )
        c5 = c4.clone()
        c5[16:32:4] = -1
        f5, cs5 = _make_frame(
            c4, c5, alphas, run_id="run-vts", key=key, kind="patch",
            base_version=4, new_version=5, base_checksum=cs4,
        )
        c6 = c5.clone()
        c6[32:48:4] = -1
        f6, cs6 = _make_frame(
            c5, c6, alphas, run_id="run-vts", key=key, kind="patch",
            base_version=5, new_version=6, base_checksum=cs5,
        )
        for f in (f4, f5, f6):
            ok, e, _ = log.append(f, composer_id=0)
            assert ok and log.wait_applied(e.lsn, 5.0)

        # Before backdating: both v5 and v6 are fresh -> deferred.
        items_fresh, _ = log.plan(
            [(wk, 4, cs4)], want_all=True, jump_patches=True,
            priority_keys=set(), max_staleness_versions=4, max_staleness_seconds=1800.0,
        )
        assert items_fresh == []

        now = time.time()
        # Simulate v5 landed 1805s ago and v6 landed 1s ago (slot.updated_at is fresh!).
        with log._lock:
            log._version_timestamps[wk][5] = now - 1805.0
            log._version_timestamps[wk][6] = now - 1.0
            log._slots[wk].updated_at = now - 1.0

        # Learner at v4 missed v5 1805s ago (> T=1800s) -> MUST serve immediately despite fresh v6!
        items, _ = log.plan(
            [(wk, 4, cs4)], want_all=True, jump_patches=True,
            priority_keys=set(), max_staleness_versions=4, max_staleness_seconds=1800.0,
        )
        assert items and items[-1].wire_key == wk and items[-1].new_version == 6
    finally:
        log.close()
        store.close()


def test_routed_tracker_gated_and_isolated_in_binding_step_hook(monkeypatch):
    """Routed tracker in LegacyExpertBinding.after_optimizer_step must be OFF by default and exception-isolated."""
    import contextlib
    import threading
    from types import SimpleNamespace
    from mesh.runtime.legacy_expert_binding import SparkLegacyExpertAdapter

    calls = {"tracker": 0, "poll": 0}

    class _BoomTracker:
        def record_from_coordinator(self, coord, *, step):
            calls["tracker"] += 1
            raise RuntimeError("simulated device read boom")

        def active_wire_keys(self, *, step):
            return {"moe0.expert0"}

    class _StubController:
        def poll(self, *, completed_step):
            calls["poll"] += 1
            return {"step": completed_step}

    b = object.__new__(SparkLegacyExpertAdapter)
    b._lock = threading.RLock()
    b._started = False
    b.degraded = False
    b._connected = True
    b._safe_point_ctx = lambda: contextlib.nullcontext()
    b._native = SimpleNamespace()
    b.mesh = SimpleNamespace(set_routed_experts=lambda ks: None)
    b._routed_tracker = _BoomTracker()
    b._coordinator = SimpleNamespace(runtimes=())
    b.controller = _StubController()
    b._refresh_updated_experts = lambda *, step: 0
    b.steps_notified = 0
    b.owned_expert_folds = 0
    b.peer_expert_installs = 0

    from mesh.runtime.legacy_expert_profile import (
        DEFAULT_EXPERT_LANE_POLICY,
        extract_expert_lane_policy,
        scale_1k_expert_lane_config,
    )

    # 1) Default sealed policy (routed_sync=False): tracker MUST NOT be called.
    b.expert_lane_policy = DEFAULT_EXPERT_LANE_POLICY
    res_off = b.after_optimizer_step(1)
    assert calls["tracker"] == 0, "routed tracker ran while sealed routed_sync is OFF"
    assert calls["poll"] == 1
    assert not b.degraded and not res_off.get("degraded")

    # 2) Enabled sealed policy (routed_sync=True): tracker exception MUST NOT degrade binding or skip poll.
    b.expert_lane_policy = extract_expert_lane_policy(scale_1k_expert_lane_config(routed_sync=True))
    res_on = b.after_optimizer_step(2)
    assert calls["tracker"] == 1
    assert calls["poll"] == 2
    assert not b.degraded and not res_on.get("degraded")
