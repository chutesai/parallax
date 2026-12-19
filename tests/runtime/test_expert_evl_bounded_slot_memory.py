"""Failing-first tests for bounded in-memory EVL _slots tensor residency (the design record 20:50Z / REVIEW_relaymem F2)."""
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
        update_id=f"mem-{key.layer_index}-{key.expert_id}-{new_version}",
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


from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config


def test_evl_slot_tensors_bounded_evict_hydrate_and_bounded_recovery(tmp_dir):
    """EVL _slots caps resident tensor bytes across many keys, hydrates evicted slots on demand, and bounds recovery RAM."""
    n_keys = 16
    n_trits = 65536  # ~64 KiB per slot tensor
    # Budget allows at most ~3 resident slots (~200 KiB) out of 16 (~1 MiB)
    budget_bytes = 200 * 1024
    sealed_cfg = scale_1k_expert_lane_config(slot_tensor_budget_bytes=budget_bytes)

    db_path = str(tmp_dir / "bounded.db")
    store = BackboneStore(db_path)
    log = ExpertVersionLog("run-slotmem", store, journal=False, expert_lane_config=sealed_cfg)
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    ref_v1: dict[str, tuple[torch.Tensor, str]] = {}
    ref_v2: dict[str, tuple[torch.Tensor, str]] = {}
    try:
        # 1) Append v1 keyframes + v2 patches for all 16 keys
        for e in range(n_keys):
            key = ExpertStateKey(0, e)
            wk = key.wire_key
            c1 = torch.zeros(n_trits, dtype=torch.int8)
            c1[0::4] = 1
            c1[2::4] = -1
            c1[e * 4] = -1
            f1, cs1 = _make_frame(
                c1, c1, alphas, run_id="run-slotmem", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            ok, ent1, _ = log.append(f1, composer_id=0)
            assert ok and log.wait_applied(ent1.lsn, 5.0)
            ref_v1[wk] = (c1, cs1)

            c2 = c1.clone()
            c2[100:164:4] = 0
            c2[101:164:4] = 1
            f2, cs2 = _make_frame(
                c1, c2, alphas, run_id="run-slotmem", key=key, kind="patch",
                base_version=1, new_version=2, base_checksum=cs1,
            )
            ok, ent2, _ = log.append(f2, composer_id=0)
            assert ok and log.wait_applied(ent2.lsn, 5.0)
            ref_v2[wk] = (c2, cs2)

        stats = log.slot_memory_stats()
        assert stats["keys"] == n_keys
        assert stats["resident_bytes"] <= budget_bytes, f"over budget: {stats}"
        assert stats["resident_keys"] <= 3, f"expected <=3 resident slots, got {stats}"
        assert stats["evictions"] >= n_keys - 3

        # 2) Evicted key (moe0.expert0) can still receive a new patch v2 -> v3 via on-demand hydration!
        key0 = ExpertStateKey(0, 0)
        wk0 = key0.wire_key
        c2_0, cs2_0 = ref_v2[wk0]
        c3_0 = c2_0.clone()
        c3_0[200:264:4] = 0
        c3_0[201:264:4] = -1
        f3, cs3_0 = _make_frame(
            c2_0, c3_0, alphas, run_id="run-slotmem", key=key0, kind="patch",
            base_version=2, new_version=3, base_checksum=cs2_0,
        )
        ok, ent3, _ = log.append(f3, composer_id=0)
        assert ok and log.wait_applied(ent3.lsn, 5.0)

        # Consolidated jump v1 -> v3 for key0 (after evicting key0 again by touching other keys)
        items, trunc = log.plan([(wk0, 1, ref_v1[wk0][1])], want_all=False, jump_patches=True)
        assert not trunc and len(items) >= 1
        cur_codes = ref_v1[wk0][0].clone()
        for it in items:
            art = ExpertStateArtifact.from_bytes(it.payload)
            dec = decode_federated_expert_state(
                art.payload, cur_codes,
                expected_kind=it.kind, expected_base_version=it.base_version,
                expected_new_version=it.new_version, expected_state_checksum=it.new_checksum,
            )
            cur_codes = dec.codes
        assert torch.equal(cur_codes, c3_0)

        # Evicted key (moe0.expert1) can still serve a cold-joiner absolute keyframe byte-exact!
        wk1 = "moe0.expert1"
        abs_items, trunc_a = log.plan([(wk1, -1, "")], want_all=False)
        assert not trunc_a and len(abs_items) == 1 and abs_items[0].kind == "keyframe"
        dec1 = decode_federated_expert_state(
            ExpertStateArtifact.from_bytes(abs_items[0].payload).payload,
            torch.empty(0, dtype=torch.int8),
            expected_kind="keyframe", expected_base_version=-1,
            expected_new_version=2, expected_state_checksum=ref_v2[wk1][1],
        )
        assert torch.equal(dec1.codes, ref_v2[wk1][0])

        root_before = log.root()
        stats_after = log.slot_memory_stats()
        assert stats_after["resident_bytes"] <= budget_bytes
        assert stats_after["reloads"] >= 1
    finally:
        log.close()

    # 3) Recovery on restart must ALSO stay within budget_bytes and preserve exact root!
    log2 = ExpertVersionLog("run-slotmem", store, journal=False, expert_lane_config=sealed_cfg)
    log2.start()
    try:
        assert log2.root() == root_before
        rec_stats = log2.slot_memory_stats()
        assert rec_stats["keys"] == n_keys
        assert rec_stats["resident_bytes"] <= budget_bytes, f"recovery exceeded budget: {rec_stats}"
    finally:
        log2.close()
        store.close()


def test_evl_slot_tensors_kill_switch_restores_unbounded_residency(tmp_dir, monkeypatch):
    """MESH_EVL_BOUNDED_SLOTS=0 disables slot tensor eviction."""
    monkeypatch.setenv("MESH_EVL_BOUNDED_SLOTS", "0")
    store = BackboneStore(str(tmp_dir / "unbounded.db"))
    log = ExpertVersionLog("run-unbounded", store, journal=False)
    log.start()
    try:
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
        for e in range(6):
            key = ExpertStateKey(0, e)
            c = torch.zeros(16384, dtype=torch.int8)
            c[0::4] = 1
            f, _ = _make_frame(
                c, c, alphas, run_id="run-unbounded", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            ok, ent, _ = log.append(f, composer_id=0)
            assert ok and log.wait_applied(ent.lsn, 5.0)
        stats = log.slot_memory_stats()
        assert stats["keys"] == 6
        assert stats["resident_keys"] == 6
        assert stats["evictions"] == 0
    finally:
        log.close()
        store.close()


def test_evl_slot_window_default_off(tmp_dir, monkeypatch):
    """MESH_EVL_BOUNDED_SLOTS is OFF by default until scale proofs pass."""
    monkeypatch.delenv("MESH_EVL_BOUNDED_SLOTS", raising=False)
    monkeypatch.delenv("MESH_EVL_SLOT_TENSOR_BUDGET_BYTES", raising=False)
    store = BackboneStore(str(tmp_dir / "default_off.db"))
    log = ExpertVersionLog("run-default-off", store, journal=False)
    try:
        stats = log.slot_memory_stats()
        assert stats["budget_bytes"] is None
    finally:
        store.close()


def test_evl_slot_window_no_pin_leak_on_multi_version_batch(tmp_dir):
    """Installing multiple versions of the same key in one applier batch must not leak pins."""
    store = BackboneStore(str(tmp_dir / "pinleak.db"))
    log = ExpertVersionLog(
        "run-pinleak",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        # Hold the applier so 3 versions per key land in one batch per worker.
        log._paused.set()
        last_lsn = 0
        for e in range(8):
            key = ExpertStateKey(0, e)
            c1 = torch.zeros(65536, dtype=torch.int8)
            c1[0::4] = 1
            c1[e * 4] = -1
            f1, cs1 = _make_frame(
                c1, c1, alphas, run_id="run-pinleak", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            ok, ent1, _ = log.append(f1, composer_id=0)
            assert ok

            c2 = c1.clone()
            c2[64:128:4] = -1
            f2, cs2 = _make_frame(
                c1, c2, alphas, run_id="run-pinleak", key=key, kind="patch",
                base_version=1, new_version=2, base_checksum=cs1,
            )
            ok, ent2, _ = log.append(f2, composer_id=0)
            assert ok

            c3 = c2.clone()
            c3[128:192:4] = -1
            f3, _cs3 = _make_frame(
                c2, c3, alphas, run_id="run-pinleak", key=key, kind="patch",
                base_version=2, new_version=3, base_checksum=cs2,
            )
            ok, ent3, _ = log.append(f3, composer_id=0)
            assert ok
            last_lsn = max(last_lsn, ent3.lsn)

        # Release the applier and wait for all rows to commit and flush.
        log._paused.clear()
        log._wake.set()
        assert log.wait_applied(last_lsn, 10.0)

        stats = log.slot_memory_stats()
        assert stats["keys"] == 8
        assert stats["resident_keys"] == 0, f"pin leak kept slots resident: {stats}"
        assert stats["resident_bytes"] == 0, f"pin leak kept bytes resident: {stats}"
        assert stats["evictions"] >= 8
        assert stats["pinned_keys"] == 0, f"unflushed pins leaked: {stats}"
        assert stats["pinned_total"] == 0, f"unflushed pins leaked: {stats}"
        assert log.check_slot_pins_idle()
    finally:
        log.close()
        store.close()


def test_evl_applier_holds_slot_across_concurrent_eviction_during_decode(tmp_dir, monkeypatch):
    """Concurrent eviction between hydration and patch decode must not null slot.codes or lose the patch."""
    store = BackboneStore(str(tmp_dir / "race_evict.db"))
    log = ExpertVersionLog(
        "run-race-evict",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        c1 = torch.zeros(16384, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-race-evict", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, ent1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(ent1.lsn, 5.0)
        assert log.slot_memory_stats()["resident_keys"] == 0

        # Simulate another thread running eviction right as _hydrate_slot finishes.
        orig_hydrate = log._hydrate_slot
        eviction_attempted = {"count": 0}

        def _racy_hydrate(k, *, clone=False):
            res = orig_hydrate(k, clone=clone)
            with log._lock:
                log._evict_slot_tensors_locked()
            eviction_attempted["count"] += 1
            return res

        monkeypatch.setattr(log, "_hydrate_slot", _racy_hydrate)

        c2 = c1.clone()
        c2[16:64:4] = -1
        f2, cs2 = _make_frame(
            c1, c2, alphas, run_id="run-race-evict", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        ok, ent2, _ = log.append(f2, composer_id=0)
        assert ok and log.wait_applied(ent2.lsn, 5.0)

        assert eviction_attempted["count"] >= 1
        assert log.tail()[wk] == (2, cs2), f"patch lost under concurrent eviction: {log.tail()}"
        assert log.metrics()["evl_apply_failures"] == 0
        assert log.check_slot_pins_idle()
    finally:
        log.close()
        store.close()


def test_evl_decode_failure_quarantines_instead_of_deleting_row(tmp_dir, monkeypatch):
    """A decode failure must quarantine and alarm without deleting the log row."""
    monkeypatch.setenv("MESH_EVL_BOUNDED_SLOTS", "0")
    store = BackboneStore(str(tmp_dir / "quarantine.db"))
    log = ExpertVersionLog("run-quarantine", store, journal=False)
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        key = ExpertStateKey(0, 1)
        wk = key.wire_key
        c1 = torch.zeros(16384, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-quarantine", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, ent1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(ent1.lsn, 5.0)

        c2 = c1.clone()
        c2[16:64:4] = -1
        f2_good, cs2 = _make_frame(
            c1, c2, alphas, run_id="run-quarantine", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        art = ExpertStateArtifact.from_bytes(f2_good)
        corrupt_payload = bytearray(art.payload)
        corrupt_payload[-1] ^= 0xFF
        bad_art = ExpertStateArtifact.create(
            run_id="run-quarantine",
            membership_epoch=0,
            key=key,
            kind="patch",
            codec="federated-relora-state-v2",
            base_version=1,
            new_version=2,
            update_id="bad-patch-v2",
            source_step=64,
            activation_step=65,
            base_checksum=cs1,
            new_checksum=cs2,
            payload=bytes(corrupt_payload),
            writer_term=1,
            assignment_revision=1,
        )
        ok, ent_bad, _ = log.append(bad_art.to_bytes(), composer_id=0)
        assert ok and log.wait_applied(ent_bad.lsn, 5.0)

        # Row must NOT be deleted from the durable log; it must be quarantined.
        rows = store.evl_rows("run-quarantine", wire_key=wk)
        lsns = [int(r["lsn"]) for r in rows]
        assert ent_bad.lsn in lsns, f"corrupt patch row was deleted from log! lsns={lsns}"
        assert log.tail()[wk] == (1, cs1)
        assert log.metrics()["evl_apply_failures"] >= 1
        assert log.metrics()["evl_rows_quarantined"] >= 1
        qrows = log.quarantined_rows()
        assert any(q["lsn"] == ent_bad.lsn and q["wire_key"] == wk for q in qrows)

        # A valid owner patch for v1->v2 still installs cleanly after quarantine.
        ok, ent_good, _ = log.append(f2_good, composer_id=0)
        assert ok and log.wait_applied(ent_good.lsn, 5.0)
        assert log.tail()[wk] == (2, cs2)
    finally:
        log.close()
        store.close()


def test_evl_inflight_hydrations_bounded_by_bytes_and_singleflight(tmp_dir, monkeypatch):
    """Concurrent hydrations must respect MESH_EVL_HYDRATION_INFLIGHT_BYTES and coalesce same-key work."""
    import concurrent.futures
    import threading
    import time

    n_keys = 12
    n_trits = 65536  # ~64 KiB per slot
    slot_bytes = n_trits + 64
    # Allow at most ~2 concurrent hydrations (~140 KiB) across 12 keys.
    inflight_budget = 140 * 1024
    monkeypatch.setenv("MESH_EVL_HYDRATION_INFLIGHT_BYTES", str(inflight_budget))

    store = BackboneStore(str(tmp_dir / "inflight.db"))
    log = ExpertVersionLog(
        "run-inflight",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        for e in range(n_keys):
            key = ExpertStateKey(0, e)
            c1 = torch.zeros(n_trits, dtype=torch.int8)
            c1[0::4] = 1
            c1[e * 4] = -1
            f1, _ = _make_frame(
                c1, c1, alphas, run_id="run-inflight", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            ok, ent1, _ = log.append(f1, composer_id=0)
            assert ok and log.wait_applied(ent1.lsn, 5.0)

        assert log.slot_memory_stats()["resident_keys"] == 0

        # Wrap _reconstruct_slot_tensors to measure true concurrent active reconstructions.
        orig_reconstruct = log._reconstruct_slot_tensors
        mu = threading.Lock()
        active_now = [0]
        peak_active = [0]
        calls_per_key: dict[str, int] = {}

        def _slow_reconstruct(k, v, cs):
            with mu:
                active_now[0] += 1
                if active_now[0] > peak_active[0]:
                    peak_active[0] = active_now[0]
                calls_per_key[k] = calls_per_key.get(k, 0) + 1
            time.sleep(0.04)
            try:
                return orig_reconstruct(k, v, cs)
            finally:
                with mu:
                    active_now[0] -= 1

        monkeypatch.setattr(log, "_reconstruct_slot_tensors", _slow_reconstruct)

        # 1) Burst across 12 distinct keys concurrently -> must cap active hydrations to <= 2.
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(log._hydrate_slot, f"moe0.expert{e}", clone=True) for e in range(n_keys)]
            views = [f.result(timeout=15.0) for f in futs]
        assert all(v is not None and v.tensors_loaded() for v in views)
        assert peak_active[0] <= 2, f"unbounded concurrent hydrations: peak={peak_active[0]} (budget allows <=2)"
        stats = log.slot_memory_stats()
        assert stats["hydration_inflight_peak_bytes"] <= inflight_budget + slot_bytes

        # 2) Same-key burst (6 threads hydrate moe0.expert0 at once) -> single-flight coalesces to 1 read.
        calls_per_key.clear()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(log._hydrate_slot, "moe0.expert0", clone=True) for _ in range(6)]
            same_views = [f.result(timeout=15.0) for f in futs]
        assert all(v is not None and v.tensors_loaded() for v in same_views)
        assert calls_per_key.get("moe0.expert0", 0) == 1, f"duplicate same-key hydrations: {calls_per_key}"
        assert log.metrics()["evl_hydration_singleflight_coalesced"] >= 1
        assert log.check_slot_pins_idle()
    finally:
        log.close()
        store.close()


def test_evl_absolute_acquires_encode_slot_before_hydrating(tmp_dir):
    """When encode slots are busy, _absolute must return _ENCODE_BUSY without hydrating."""
    from mesh.runtime.backbone.expert_log import _ENCODE_BUSY

    store = BackboneStore(str(tmp_dir / "encorder.db"))
    log = ExpertVersionLog(
        "run-encorder",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        c1 = torch.zeros(16384, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-encorder", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, ent1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(ent1.lsn, 5.0)
        c2 = c1.clone()
        c2[16:32:4] = -1
        f2, _ = _make_frame(
            c1, c2, alphas, run_id="run-encorder", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        ok, ent2, _ = log.append(f2, composer_id=0)
        assert ok and log.wait_applied(ent2.lsn, 5.0)

        # Exhaust all encode slots.
        taken = 0
        while log._encode_slots.acquire(blocking=False):
            taken += 1
        hydrate_called = {"n": 0}

        def _should_not_hydrate():
            hydrate_called["n"] += 1
            return log._hydrate_slot(wk, clone=True)

        try:
            with log._lock:
                meta = log._slots[wk].meta()
            res = log._absolute(wk, meta, bounded=True, clone_view=_should_not_hydrate)
            assert res is _ENCODE_BUSY
            assert hydrate_called["n"] == 0, "hydrated before acquiring encode slot!"
        finally:
            for _ in range(taken):
                log._encode_slots.release()
    finally:
        log.close()
        store.close()


def test_evl_applier_retries_transient_hydration_failure(tmp_dir, monkeypatch):
    """A transient hydration failure must be retried instead of permanently parking a valid patch."""
    store = BackboneStore(str(tmp_dir / "retryhyd.db"))
    log = ExpertVersionLog(
        "run-retryhyd",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        c1 = torch.zeros(16384, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-retryhyd", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, ent1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(ent1.lsn, 5.0)

        orig_hydrate = log._hydrate_slot
        attempts = {"n": 0}

        def _flaky_hydrate(k, *, clone=False):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return None  # transient miss
            return orig_hydrate(k, clone=clone)

        monkeypatch.setattr(log, "_hydrate_slot", _flaky_hydrate)

        c2 = c1.clone()
        c2[16:48:4] = -1
        f2, cs2 = _make_frame(
            c1, c2, alphas, run_id="run-retryhyd", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        ok, ent2, _ = log.append(f2, composer_id=0)
        assert ok and log.wait_applied(ent2.lsn, 5.0)
        assert attempts["n"] >= 2
        assert log.tail()[wk] == (2, cs2), f"patch parked on transient hydration miss: {log.tail()}"
        assert log.gapped_keys() == []
        assert log.metrics()["evl_hydration_retries"] >= 1
    finally:
        log.close()
        store.close()


def test_evl_absolute_and_consolidated_singleflight_prevents_thundering_herd(tmp_dir, monkeypatch):
    """Concurrent cold-joiners/readers for the same (key, version) must encode once, not stampede."""
    import concurrent.futures
    import threading
    import time

    store = BackboneStore(str(tmp_dir / "singleflight_build.db"))
    log = ExpertVersionLog(
        "run-sf-build",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        key = ExpertStateKey(0, 0)
        wk = key.wire_key
        c1 = torch.zeros(16384, dtype=torch.int8)
        c1[0::4] = 1
        f1, cs1 = _make_frame(
            c1, c1, alphas, run_id="run-sf-build", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, e1, _ = log.append(f1, composer_id=0)
        assert ok and log.wait_applied(e1.lsn, 5.0)

        c2 = c1.clone()
        c2[16:48:4] = -1
        f2, cs2 = _make_frame(
            c1, c2, alphas, run_id="run-sf-build", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=cs1,
        )
        ok, e2, _ = log.append(f2, composer_id=0)
        assert ok and log.wait_applied(e2.lsn, 5.0)

        c3 = c2.clone()
        c3[64:96:4] = -1
        f3, _cs3 = _make_frame(
            c2, c3, alphas, run_id="run-sf-build", key=key, kind="patch",
            base_version=2, new_version=3, base_checksum=cs2,
        )
        ok, e3, _ = log.append(f3, composer_id=0)
        assert ok and log.wait_applied(e3.lsn, 5.0)

        mu = threading.Lock()
        abs_encodes = [0]
        cons_reconstructs = [0]
        orig_enc_abs = log._encode_absolute
        orig_reconstruct = log._reconstruct

        def _slow_enc_abs(slot):
            with mu:
                abs_encodes[0] += 1
            time.sleep(0.05)
            return orig_enc_abs(slot)

        def _slow_reconstruct(k, v, cs):
            with mu:
                cons_reconstructs[0] += 1
            time.sleep(0.05)
            return orig_reconstruct(k, v, cs)

        monkeypatch.setattr(log, "_encode_absolute", _slow_enc_abs)
        monkeypatch.setattr(log, "_reconstruct", _slow_reconstruct)

        # 1) 8 concurrent cold-joiners request absolute for v3 -> MUST encode exactly ONCE!
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(log.plan, [(wk, -1, "")], want_all=False) for _ in range(8)]
            results = [f.result(timeout=10.0) for f in futs]
        assert all(len(items) == 1 and not trunc for items, trunc in results)
        assert abs_encodes[0] == 1, f"cold-join thundering herd: {abs_encodes[0]} duplicate encodes!"

        # 2) 8 concurrent learners request consolidated v1->v3 -> MUST reconstruct/encode ONCE!
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(log.plan, [(wk, 1, cs1)], want_all=False, jump_patches=True)
                for _ in range(8)
            ]
            cresults = [f.result(timeout=10.0) for f in futs]
        assert all(len(items) == 1 and items[0].kind == "patch" and not trunc for items, trunc in cresults)
        assert cons_reconstructs[0] == 1, f"consolidation thundering herd: {cons_reconstructs[0]} duplicate builds!"
        assert log.metrics()["evl_build_singleflight_coalesced"] >= 2
    finally:
        log.close()
        store.close()


def test_evl_consolidated_respects_encode_slots_and_inflight_byte_budget(tmp_dir, monkeypatch):
    """Item 5: consolidation path MUST take an encode slot and reserve hydration byte budget
    before cloning view or rebuilding old_codes."""
    import concurrent.futures
    import threading
    import time

    n_keys = 8
    n_trits = 65536  # ~64 KiB per slot
    monkeypatch.setenv("MESH_BACKBONE_EVL_MAX_CONCURRENT_ENCODES", "1")
    monkeypatch.setenv("MESH_EVL_HYDRATION_INFLIGHT_BYTES", str(256 * 1024))

    store = BackboneStore(str(tmp_dir / "cons_bound.db"))
    log = ExpertVersionLog(
        "run-cons-bound",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(slot_tensor_budget_bytes=0),
    )
    log.start()
    alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
    try:
        base_csums = {}
        for e in range(n_keys):
            key = ExpertStateKey(0, e)
            c1 = torch.zeros(n_trits, dtype=torch.int8)
            c1[0::4] = 1
            c1[e * 4] = -1
            f1, cs1 = _make_frame(
                c1, c1, alphas, run_id="run-cons-bound", key=key, kind="keyframe",
                base_version=-1, new_version=1,
            )
            c2 = c1.clone()
            c2[16:32:4] = -1
            f2, cs2 = _make_frame(
                c1, c2, alphas, run_id="run-cons-bound", key=key, kind="patch",
                base_version=1, new_version=2, base_checksum=cs1,
            )
            c3 = c2.clone()
            c3[32:48:4] = -1
            f3, _cs3 = _make_frame(
                c2, c3, alphas, run_id="run-cons-bound", key=key, kind="patch",
                base_version=2, new_version=3, base_checksum=cs2,
            )
            for f in (f1, f2, f3):
                ok, ent, _ = log.append(f, composer_id=0)
                assert ok and log.wait_applied(ent.lsn, 5.0)
            base_csums[key.wire_key] = cs1

        # 1) Hold the single encode slot -> plan() MUST NOT clone or reconstruct in _consolidated!
        reconstruct_calls = [0]
        orig_reconstruct = log._reconstruct

        def _counting_reconstruct(*a, **kw):
            reconstruct_calls[0] += 1
            return orig_reconstruct(*a, **kw)

        monkeypatch.setattr(log, "_reconstruct", _counting_reconstruct)
        assert log._encode_slots is not None
        assert log._encode_slots.acquire(blocking=False)
        try:
            items, truncated = log.plan(
                [("moe0.expert0", 1, base_csums["moe0.expert0"])],
                want_all=False, jump_patches=True,
            )
            assert truncated is True, "plan must report truncated when encode slot is busy for consolidation"
            assert items == [], "plan must not bypass encode slot or serve fallback chain while busy"
            assert reconstruct_calls[0] == 0, "_consolidated reconstructed old_codes without holding an encode slot!"
        finally:
            log._encode_slots.release()

        # 2) With encode slot free and concurrency=8, peak concurrent consolidations MUST be <= 1
        #    and hydration_inflight_peak_bytes MUST account for consolidation memory!
        mu = threading.Lock()
        active_cons = [0]
        peak_cons = [0]

        def _slow_reconstruct(*a, **kw):
            with mu:
                active_cons[0] += 1
                peak_cons[0] = max(peak_cons[0], active_cons[0])
            time.sleep(0.03)
            try:
                return orig_reconstruct(*a, **kw)
            finally:
                with mu:
                    active_cons[0] -= 1

        monkeypatch.setattr(log, "_reconstruct", _slow_reconstruct)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_keys) as pool:
            futs = [
                pool.submit(
                    log.plan,
                    [(f"moe0.expert{e}", 1, base_csums[f"moe0.expert{e}"])],
                    want_all=False,
                    jump_patches=True,
                )
                for e in range(n_keys)
            ]
            _results = [f.result(timeout=15.0) for f in futs]

        assert peak_cons[0] == 1, f"consolidation exceeded encode slot cap: peak={peak_cons[0]}"
        assert log.slot_memory_stats()["hydration_inflight_bytes"] == 0
        assert log.slot_memory_stats()["hydration_inflight_peak_bytes"] >= n_trits * 2
    finally:
        log.close()
        store.close()
