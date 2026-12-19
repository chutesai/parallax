"""Failing-first tests for Item 3 (B3): bounded .cidx disk cache with LRU eviction (default 40 GiB)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import pytest

from mesh.data import canon_index
from mesh.data.canon_authority_state import _ExactBlockSizeLookup
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import CanonCorpusStore
from tests.data.test_canon_dataserve import _make_val_artifact, _write_synthetic_member


def _make_multi_member_corpus(tmp_path: Path, n_members: int = 5, blocks_per_member: int = 8):
    canon_root = tmp_path / "canon_root"
    canon_root.mkdir()
    names = []
    for i in range(n_members):
        m = f"mem_{i:02d}"
        names.append(m)
        _write_synthetic_member(
            canon_root,
            m,
            n_blocks=blocks_per_member,
            tokens_per_block=8192,
            lane="web",
            domain="web",
            seed_offset=100 + i,
        )
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=4096)
    cidx_dir = tmp_path / "cidx_cache"
    cidx_dir.mkdir()
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=500_000,
        member_filter=names,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return canon_root, val_dir, cidx_dir, manifest_path, names


def test_default_cidx_cap_is_measured_64_gib():
    """Default .cidx disk cap must be 64 GiB (sized from S1 measurement; N1/B3)."""
    assert hasattr(canon_index, "DEFAULT_CIDX_MAX_BYTES")
    assert canon_index.DEFAULT_CIDX_MAX_BYTES == 64 * (1 << 30)


def test_cidx_disk_cache_lru_eviction_and_rebuild(tmp_path: Path):
    """CanonCorpusStore must cap .cidx disk usage via LRU eviction, preserve .file_roots.json, and rebuild cleanly."""
    canon_root, val_dir, cidx_dir, manifest_path, names = _make_multi_member_corpus(tmp_path, n_members=5)

    # First measure single .cidx file size by building 1 file via a temporary store
    probe_dir = tmp_path / "probe_cidx"
    probe_store = CanonCorpusStore(canon_root, manifest_path, val_dir=val_dir, cidx_cache_dir=probe_dir)
    try:
        frame0 = probe_store.get_block_frame(names[0], 0)
        assert len(frame0) > 100
        single_cidx_size = next(probe_dir.rglob("*.cidx")).stat().st_size
        assert single_cidx_size > 0
    finally:
        probe_store.close()

    # Allow room for at most 2 .cidx files (+ small slack < 1 file)
    cap_bytes = int(single_cidx_size * 2.4)
    # Remove any .cidx files created during seal so we start clean, keep *.file_roots.json
    for p in list(cidx_dir.rglob("*.cidx")):
        p.unlink()
    seal_files_before = sorted(p.name for p in cidx_dir.rglob("*.file_roots.json"))
    assert len(seal_files_before) == 5

    store = CanonCorpusStore(
        canon_root,
        manifest_path,
        val_dir=val_dir,
        cidx_cache_dir=cidx_dir,
        cidx_max_bytes=cap_bytes,
    )
    try:
        # Touch mem_00 then mem_01 (fills cap to 2 files)
        f0 = store.get_block_frame(names[0], 0)
        time.sleep(0.02)
        f1 = store.get_block_frame(names[1], 0)
        time.sleep(0.02)
        # Re-touch mem_00 so mem_00 is MRU and mem_01 is LRU!
        f0_again = store.get_block_frame(names[0], 1)
        assert len(f0_again) > 100
        time.sleep(0.02)
        # Now touch mem_02 -> MUST evict mem_01 (LRU), NOT mem_00!
        f2 = store.get_block_frame(names[2], 0)
        assert len(f2) > 100

        cidx_files_after = list(cidx_dir.rglob("*.cidx"))
        total_disk = sum(p.stat().st_size for p in cidx_files_after)
        assert total_disk <= cap_bytes, f"disk usage {total_disk} exceeded cap {cap_bytes}"
        assert len(cidx_files_after) <= 2

        remaining_parents = {p.parent.name for p in cidx_files_after}
        assert names[0] in remaining_parents, f"MRU {names[0]} was wrongly evicted; remaining={remaining_parents}"
        assert names[2] in remaining_parents
        assert names[1] not in remaining_parents, f"LRU {names[1]} should have been evicted"

        # Touch remaining members -> disk usage ALWAYS stays <= cap_bytes
        for m in names[3:]:
            time.sleep(0.01)
            assert len(store.get_block_frame(m, 0)) > 100
            cur_disk = sum(p.stat().st_size for p in cidx_dir.rglob("*.cidx"))
            assert cur_disk <= cap_bytes

        # Evicted member (mem_01) can still be fetched transparently (rebuilds .cidx on demand)
        f1_rebuilt = store.get_block_frame(names[1], 0)
        assert f1_rebuilt == f1

        # Status reports disk cache telemetry and evictions > 0
        st = store.status_dict()
        assert st["cidx_disk_max_bytes"] == cap_bytes
        assert st["cidx_disk_bytes"] <= cap_bytes
        assert st["cidx_disk_evictions"] >= 3

        # Mode-1 *.file_roots.json files were NEVER deleted by .cidx eviction
        seal_files_after = sorted(p.name for p in cidx_dir.rglob("*.file_roots.json"))
        assert seal_files_after == seal_files_before
    finally:
        store.close()


def test_exact_block_lookup_reads_existing_cidx_and_never_rebuilds(tmp_path: Path):
    """Relay _ExactBlockSizeLookup reads pre-existing .cidx files without ever rebuilding on miss (N1)."""
    canon_root, val_dir, cidx_dir, manifest_path, names = _make_multi_member_corpus(tmp_path, n_members=4)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for p in list(cidx_dir.rglob("*.cidx")):
        p.unlink()

    # On empty cidx_dir, relay lookup MUST return None and create ZERO .cidx files!
    lookup = _ExactBlockSizeLookup(canon_root, cidx_dir)
    try:
        m0 = manifest["members"][0]
        assert lookup.block_tokens(m0["member"], m0["gen_dir"], 0) is None
        assert list(cidx_dir.rglob("*.cidx")) == []
        assert lookup.cache_misses >= 1

        # Once origin builds the .cidx file, relay lookup reads exact ntok immediately!
        store = CanonCorpusStore(canon_root, manifest_path, val_dir=val_dir, cidx_cache_dir=cidx_dir)
        try:
            assert len(store.get_block_frame(m0["member"], 0)) > 100
        finally:
            store.close()
        assert lookup.block_tokens(m0["member"], m0["gen_dir"], 0) == 8192
        assert lookup.cache_hits >= 1
    finally:
        lookup.close()
