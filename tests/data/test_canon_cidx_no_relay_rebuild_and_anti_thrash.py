"""Regression tests for N1: measured .cidx sizing, grant-window anti-thrash eviction, and zero rebuilds in relay grant RPC."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from mesh.data import canon_index
from mesh.data.canon_authority_state import CanonManifestStore, _ExactBlockSizeLookup, allocate_canon_range, init_canon_sched
from mesh.data.canon_index import CidxDiskCache
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_server import CanonCorpusStore
from mesh.data.canon_trust import sign_canon_manifest
from mesh.wire import envelope
from tests.data.test_canon_cidx_lru_cache import _make_multi_member_corpus
from tests.data.test_canon_dataserve import _make_v1_canon_run_object


def test_cidx_default_cap_sized_from_s1_measurement():
    """Default .cidx cap is sized from S1 measurement (64 GiB single-volume default, 160 GiB full-S1 constant)."""
    assert canon_index.DEFAULT_CIDX_MAX_BYTES == 64 * (1 << 30)
    assert canon_index.FULL_S1_CIDX_EST_BYTES >= 155 * (1 << 30)
    assert canon_index.DEFAULT_CIDX_PROTECT_WINDOW_S >= 120.0


def test_relay_grant_path_never_rebuilds_cidx_on_miss(tmp_path: Path, monkeypatch, caplog):
    """allocate_canon_range / _ExactBlockSizeLookup MUST NEVER call build_cidx inside a grant RPC."""
    canon_root, val_dir, cidx_dir, manifest_path, names = _make_multi_member_corpus(tmp_path, n_members=3)
    for p in list(cidx_dir.rglob("*.cidx")):
        p.unlink()

    # Poison build_cidx so any attempt to rebuild inside the grant path immediately fails!
    build_calls = {"n": 0}

    def _forbid_build(*args, **kwargs):
        build_calls["n"] += 1
        raise AssertionError("build_cidx MUST NEVER be called inside a relay grant RPC!")

    monkeypatch.setattr(canon_index, "build_cidx", _forbid_build)
    import mesh.data.canon_authority_state as cas
    if hasattr(cas, "build_cidx"):
        monkeypatch.setattr(cas, "build_cidx", _forbid_build)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    control_seed = b"k" * 32
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_genesis_id": "1" * 32,
        "run_id": "2" * 32,
        "lineage_id": "3" * 32,
    }
    m_env = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    ro = _make_v1_canon_run_object(
        binding, control_pub, m_env, manifest,
        urls=["https://127.0.0.1:19600"], tls_sha256=b"\x01" * 32,
        blocks_per_grant=2, corrupt_threshold=2,
    )
    ms = CanonManifestStore(m_env, control_pub, ro, require_initial_pin=True, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    try:
        sched = init_canon_sched(ms.manifest, binding["run_genesis_id"])
        with caplog.at_level(logging.INFO, logger="mesh.data.canon_authority_state"):
            new_sched, interval, parts, total_tok = allocate_canon_range(
                sched, ms,
                pid="a" * 64, run_genesis_id=binding["run_genesis_id"],
                target_tokens=65536, max_parts=4, max_range_tokens=1 << 20,
                max_part_tokens=1 << 18, lead_tokens=1 << 20, blocks_per_grant=2,
            )
        assert total_tok > 0
        assert len(parts) == 2
        assert build_calls["n"] == 0, "relay grant RPC attempted to call build_cidx!"
        # Zero .cidx files created by the relay!
        assert list(cidx_dir.rglob("*.cidx")) == []
        # Fallback is observable (not silent M9)
        assert ms.mean_fallback_count >= 2
        assert any("CANON_BLOCK_TOKENS_MEAN_FALLBACK" in r.getMessage() for r in caplog.records)
    finally:
        ms.close()


def test_cidx_disk_cache_protects_grant_window_entries_and_warns_on_thrash(tmp_path: Path, caplog):
    """CidxDiskCache must evict stale entries outside the grant window first, protect hot
    grant-window entries within the soft cushion, and emit CIDX_CACHE_THRASH_WARNING if forced
    to evict a hot entry to honor the hard cap.
    """
    cache_dir = tmp_path / "cidx"
    cache_dir.mkdir()

    # Create 3 files of 1000 bytes each: f_stale (age 600s), f_hot1 (age 0s), f_hot2 (age 0s)
    f_stale = cache_dir / "stale.cidx"
    f_hot1 = cache_dir / "hot1.cidx"
    f_hot2 = cache_dir / "hot2.cidx"
    f_stale.write_bytes(b"a" * 1000)
    old_ts = time.time() - 600.0
    os.utime(f_stale, (old_ts, old_ts))

    # Hard cap = 2500 bytes, soft cushion = 2000 bytes, protect window = 300s
    cache = CidxDiskCache(cache_dir, max_bytes=2500, min_protect_age_s=300.0)
    f_hot1.write_bytes(b"b" * 1000)
    cache.record_written(f_hot1)
    # Total is 2000 <= 2500 -> stale file untouched
    assert f_stale.is_file() and f_hot1.is_file()

    # Add f_hot2 (total 3000 > 2500): MUST evict f_stale (outside 300s grant window), ZERO thrash!
    f_hot2.write_bytes(b"c" * 1000)
    evicted = cache.record_written(f_hot2)
    assert f_stale in evicted
    assert not f_stale.is_file()
    assert f_hot1.is_file() and f_hot2.is_file()
    assert cache.thrash_evictions == 0

    # Now add f_hot3 while f_hot1 and f_hot2 are BOTH inside the 300s grant window (total 3000 > hard cap 2500):
    # Hard cap must still hold, oldest hot entry (f_hot1) evicted, AND CIDX_CACHE_THRASH_WARNING logged!
    f_hot3 = cache_dir / "hot3.cidx"
    f_hot3.write_bytes(b"d" * 1000)
    with caplog.at_level(logging.WARNING, logger="mesh.data.canon_index"):
        evicted2 = cache.record_written(f_hot3)
    assert f_hot1 in evicted2
    assert cache.thrash_evictions >= 1
    assert sum(p.stat().st_size for p in cache_dir.rglob("*.cidx")) <= 2500
    assert any("CIDX_CACHE_THRASH_WARNING" in r.getMessage() for r in caplog.records)
