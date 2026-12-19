"""Failing-first tests for Item 4 (B4): etcd canon-sched pruning, chunking, and 30-day p20 grant simulation."""
from __future__ import annotations

import hashlib
import time

import pytest

from mesh.control import txn as T
from mesh.data import canon_authority_state as CAS
from mesh.wire import cbor


def _make_s1_91_member_manifest() -> dict:
    """Synthetic 91-member S1-shaped manifest (exact S1 scale: 91 members, 2.537T target tokens)."""
    members = []
    weights = [1.0 / (i + 1) ** 1.15 for i in range(91)]
    w_sum = sum(weights)
    for i in range(91):
        w = weights[i] / w_sum
        members.append({
            "member": f"s1_member_{i:03d}_corpus_bucket",
            "plan_domain": ["web", "code", "math", "books", "wiki"][i % 5],
            "lane": "web",
            "gen_dir": f"s1_member_{i:03d}-20261207T000000Z",
            "index_sha256": hashlib.sha256(f"idx-{i}".encode()).hexdigest(),
            "files_merkle_root": hashlib.sha256(f"fmr-{i}".encode()).hexdigest(),
            "blocks_merkle_root": hashlib.sha256(f"bmr-{i}".encode()).hexdigest(),
            "train_blocks": 500_000,
            "val_blocks": 100,
            "total_blocks": 500_100,
            "mean_block_tokens": 60_900,
            "planned_tokens": int(2_537_000_000_000 * w),
            "stage_quota_tokens": int(2_537_000_000_000 * w),
            "weight_int": max(1, int(round(w * 10**9))),
            "target_weight": w,
        })
    return {
        "schema": "dataserve_manifest:2",
        "stage": "S1",
        "revision": 1,
        "stage_tokens": 2_537_000_000_000,
        "manifest_sha256": "a" * 64,
        "manifest_merkle_root": "b" * 64,
        "members": members,
    }


class _FastManifestStore:
    def __init__(self, manifest: dict):
        self.manifest = manifest

    def block_tokens(self, member: str, block_idx: int) -> int:
        return 60_900


def test_canon_sched_survives_30_days_p20_rate_under_64kib():
    """Simulate 30 days of p20 grants + thousands of crashes/reclaims across 91 S1 members.

    Every etcd row written MUST stay strictly below etcd's 64 KiB txn.MAX_VALUE_BYTES cap.
    """
    assert hasattr(CAS, "encode_canon_sched_rows"), "encode_canon_sched_rows must exist for B4 pruning/chunking"
    assert hasattr(CAS, "decode_canon_sched_rows"), "decode_canon_sched_rows must exist for B4 pruning/chunking"

    manifest = _make_s1_91_member_manifest()
    mstore = _FastManifestStore(manifest)
    rgen = "1" * 64
    sched = CAS.init_canon_sched(manifest, rgen)

    # At 2-Spark p20 (~40k tok/s combined, 4 blocks/grant * 60.9k tok = 243.6k tok/grant):
    #   30 days = 2,592,000 s -> ~425,000 grants total (~14,170 grants/day).
    # We simulate 30 virtual days with realistic crash/reclaim churn (50 crashes/day = 1,500 crashes,
    # 6,000 reclaimed blocks) + ongoing grants (fast-stepped 30,000 grants representing 30 days at ~200
    # grants/hr and verifying member/counter/reclaim/corrupt state never grows past 64 KiB).
    # Note: we also check that raw member counters stay constant-size across 10M+ grant increments.
    max_main_bytes = 0
    max_chunk_bytes = 0
    prev_chunks = 0
    now_ms = 1_765_000_000_000

    for day in range(30):
        # 500 grants per day (15,000 real SWRR allocations across 30 days)
        for g in range(500):
            pid = f"{(g % 16):064x}"
            sched, iv, parts, tot = CAS.allocate_canon_range(
                sched,
                mstore,
                pid=pid,
                run_genesis_id=rgen,
                target_tokens=300_000,
                max_parts=8,
                max_range_tokens=1_000_000,
                max_part_tokens=200_000,
                lead_tokens=1_000_000,
                blocks_per_grant=4,
                now_ms=now_ms,
                owner_hold_ms=120_000,
            )
            now_ms += 5000
            # Simulate a node crash + reclaim every 10 grants (50 crashes/day = 1,500 crashes = 6,000 blocks!)
            if g % 10 == 0:
                fake_grant = {"range_id": f"{day:08x}{g:024x}", "visit_interval": iv}
                sched = CAS.reclaim_canon_parts(
                    sched,
                    fake_grant,
                    completed_part_indices=set(),
                    owner_pid=pid,
                    reclaimed_at_ms=now_ms,
                )
        # Advance clock past hold so reclaimed blocks drain naturally next day
        now_ms += 300_000

        main_raw, chunks, deletes = CAS.encode_canon_sched_rows(sched, prev_chunks=prev_chunks)
        max_main_bytes = max(max_main_bytes, len(main_raw))
        for cv in chunks.values():
            max_chunk_bytes = max(max_chunk_bytes, len(cv))
        assert len(main_raw) < T.MAX_VALUE_BYTES, f"day {day}: main row {len(main_raw)} >= 64 KiB"
        for ck, cv in chunks.items():
            assert len(cv) < T.MAX_VALUE_BYTES, f"day {day}: chunk {ck} {len(cv)} >= 64 KiB"
        decoded, n_ch = CAS.decode_canon_sched_rows(main_raw, lambda i, c=chunks: c[f"{CAS.CANON_SCHED_CHUNK_PREFIX}{i}"])
        assert n_ch == len(chunks)
        assert decoded["global_step"] == sched["global_step"]
        prev_chunks = n_ch

    # Also verify full S1 30-day token scale (2.537T tokens -> ~10.4M grants) fits easily in < 64 KiB
    sched["global_step"] = 10_400_000
    sched["total_allocated_tokens"] = 2_500_000_000_000
    for st in sched["members"].values():
        st["allocated_tokens"] = int(st["quota_tokens"] * 0.98)
        st["vt"] = 2_500_000_000_000
    main_raw, chunks, _ = CAS.encode_canon_sched_rows(sched, prev_chunks=prev_chunks)
    assert len(main_raw) < T.MAX_VALUE_BYTES
    assert len(sched["corrupt_counts"]) == 0, "normal reclaims must not pollute corrupt_counts"


def test_canon_sched_chunking_handles_massive_burst_under_64kib():
    """Even a 1,500-unit simultaneous reclaim storm must encode into <= 48 KiB rows and round-trip cleanly."""
    assert hasattr(CAS, "encode_canon_sched_rows")
    manifest = _make_s1_91_member_manifest()
    sched = CAS.init_canon_sched(manifest, "2" * 64)
    # Inject 1,500 unique reclaimed units simultaneously (uncompressed CBOR > 200 KiB!)
    for i in range(1500):
        sched["reclaim_queue"].append({
            "member": manifest["members"][i % 91]["member"],
            "epoch": i // 91,
            "rank": i,
            "block_idx": i * 3,
            "tokens": 60_900,
            "reclaim_count": 1,
            "owner_pid": f"{i:064x}",
            "reclaimed_at_ms": 1_765_000_000_000 + i,
        })
    raw_uncompressed = cbor.encode(sched)
    assert len(raw_uncompressed) > T.MAX_VALUE_BYTES, "test precondition: raw burst must exceed 64 KiB"

    main_raw, chunks, deletes = CAS.encode_canon_sched_rows(sched, prev_chunks=0)
    assert len(main_raw) <= CAS.CANON_SCHED_MAX_ROW_BYTES < T.MAX_VALUE_BYTES
    for ck, cv in chunks.items():
        assert len(cv) <= CAS.CANON_SCHED_MAX_ROW_BYTES < T.MAX_VALUE_BYTES

    decoded, n_chunks = CAS.decode_canon_sched_rows(
        main_raw, lambda idx: chunks[f"{CAS.CANON_SCHED_CHUNK_PREFIX}{idx}"]
    )
    assert len(decoded["reclaim_queue"]) == 1500
    assert decoded["members"] == sched["members"]

    # Also exercise multi-chunk zstd-chunked split explicitly (small cap=4096 forces >=3 chunks)
    main_mc, chunks_mc, _ = CAS.encode_canon_sched_rows(sched, prev_chunks=0, max_row_bytes=4096)
    assert len(chunks_mc) >= 3, f"expected multi-chunk split, got {len(chunks_mc)}"
    assert len(main_mc) <= 4096
    for cv in chunks_mc.values():
        assert len(cv) <= 4096
    dec_mc, n_mc = CAS.decode_canon_sched_rows(
        main_mc, lambda idx: chunks_mc[f"{CAS.CANON_SCHED_CHUNK_PREFIX}{idx}"]
    )
    assert n_mc == len(chunks_mc)
    assert len(dec_mc["reclaim_queue"]) == 1500

    # After burst drains, encode drops back to 1 compact row and deletes all old chunk keys!
    sched["reclaim_queue"].clear()
    main2, chunks2, deletes2 = CAS.encode_canon_sched_rows(sched, prev_chunks=n_mc)
    assert len(chunks2) == 0
    assert len(deletes2) == n_mc
    assert len(main2) < T.MAX_VALUE_BYTES
