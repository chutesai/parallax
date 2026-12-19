"""Failing-first tests for relay-side EVL frame caching and zero-clone fast path (W8)."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import pytest
import torch

from mesh.runtime.async_expert_state import (
    ExpertStateArtifact,
    ExpertStateKey,
)
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.federated_relora_state import encode_federated_expert_state


def _make_mexp1_frame(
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
    writer_term: int = 1,
    lineage_epoch: int = 0,
    update_id: str | None = None,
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
        update_id=update_id or f"u-{key.layer_index}-{key.expert_id}-{new_version}",
        source_step=new_version * 32,
        activation_step=new_version * 32 + 1,
        base_checksum=base_checksum,
        new_checksum=enc.state_checksum,
        payload=enc.payload,
        writer_term=writer_term,
        assignment_revision=1,
        lineage_epoch=lineage_epoch,
    )
    return art.to_bytes(), enc.state_checksum


@pytest.fixture
def tmp_evl_dir(tmp_path):
    return tmp_path


def test_evl_1000_learners_pull_same_fold_single_disk_read(tmp_evl_dir, monkeypatch):
    """1,000 learners pulling the same fold must cost at most 1 disk read and avoid tensor clones."""
    monkeypatch.setenv("MESH_EVL_FRAME_CACHE_BYTES", str(64 * 1024 * 1024))
    store = BackboneStore(str(tmp_evl_dir / "state.db"))
    log = ExpertVersionLog("run-cache-1k", store, journal=False)
    log.start()
    try:
        key = ExpertStateKey(0, 0)
        wire_key = key.wire_key
        n = 4096
        codes_v1 = torch.zeros(n, dtype=torch.int8)
        codes_v1[0::4] = 1
        codes_v1[2::4] = -1
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)

        kf_frame, csum_v1 = _make_mexp1_frame(
            codes_v1, codes_v1, alphas,
            run_id="run-cache-1k", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, entry1, _ = log.append(kf_frame, composer_id=0)
        assert ok
        assert log.wait_applied(entry1.lsn, 5.0)

        codes_v2 = codes_v1.clone()
        codes_v2[0:64:4] = 0
        codes_v2[1:64:4] = 1
        patch_frame, csum_v2 = _make_mexp1_frame(
            codes_v1, codes_v2, alphas,
            run_id="run-cache-1k", key=key, kind="patch",
            base_version=1, new_version=2, base_checksum=csum_v1,
        )
        ok, entry2, _ = log.append(patch_frame, composer_id=0)
        assert ok
        assert log.wait_applied(entry2.lsn, 5.0)

        # Count actual disk reads on store.blobs.get during 1,000 learner pulls.
        disk_reads = {"count": 0}
        orig_get = store.blobs.get

        def counting_get(cid: str) -> bytes:
            disk_reads["count"] += 1
            return orig_get(cid)

        monkeypatch.setattr(store.blobs, "get", counting_get)

        have = [(wire_key, 1, csum_v1)]
        expected_sha = hashlib.sha256(patch_frame).hexdigest()
        cids_seen = set()
        for _ in range(1000):
            items, truncated = log.plan(have, want_all=False, jump_patches=True)
            assert not truncated
            assert len(items) == 1
            assert items[0].kind == "patch"
            assert items[0].new_version == 2
            assert hashlib.sha256(items[0].payload).hexdigest() == expected_sha
            cids_seen.add(items[0].cid)

        # 1,000 learners pulling the same fold must cost at most 1 disk read (0 if warm from append).
        assert disk_reads["count"] <= 1, f"expected <=1 disk read, got {disk_reads['count']}"
        snap = log.metrics()
        assert snap.get("evl_slot_clones_avoided", 0) >= 1000

        # FetchBlob path via get_cached_frame also costs 0 additional disk reads.
        cid = next(iter(cids_seen))
        reads_before_fetch = disk_reads["count"]
        for _ in range(1000):
            raw = log.get_cached_frame(cid)
            assert raw == patch_frame
        assert disk_reads["count"] == reads_before_fetch
    finally:
        log.close()
        store.close()


def test_evl_frame_cache_kill_switch_disables_ram_cache(tmp_evl_dir, monkeypatch):
    """Sealed frame_cache_bytes=0 disables the in-memory frame cache."""
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

    store = BackboneStore(str(tmp_evl_dir / "state_off.db"))
    log = ExpertVersionLog(
        "run-cache-off",
        store,
        journal=False,
        expert_lane_config=scale_1k_expert_lane_config(frame_cache_bytes=0),
    )
    log.start()
    try:
        key = ExpertStateKey(0, 1)
        n = 1024
        codes = torch.zeros(n, dtype=torch.int8)
        codes[0::4] = 1
        alphas = torch.tensor([0.05, 0.05], dtype=torch.float32)
        kf_frame, csum_v1 = _make_mexp1_frame(
            codes, codes, alphas,
            run_id="run-cache-off", key=key, kind="keyframe",
            base_version=-1, new_version=1,
        )
        ok, entry1, _ = log.append(kf_frame, composer_id=0)
        assert ok and log.wait_applied(entry1.lsn, 5.0)

        disk_reads = {"count": 0}
        orig_get = store.blobs.get

        def counting_get(cid: str) -> bytes:
            disk_reads["count"] += 1
            return orig_get(cid)

        monkeypatch.setattr(store.blobs, "get", counting_get)
        for _ in range(5):
            items, truncated = log.plan([], want_all=True)
            assert not truncated and len(items) == 1
        assert disk_reads["count"] >= 5
    finally:
        log.close()
        store.close()
