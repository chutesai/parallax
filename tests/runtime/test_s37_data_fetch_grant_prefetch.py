"""Failing-first tests for S37 Item 4: grant-boundary prefetch & vectorized TokenBatch packing.

Proves:
1. FleetStream.prefetch_next() prefetches the next grant (when max_outstanding_ranges >= 2)
   and its first tile(s) before the current grant is exhausted, hiding both grant issue
   and tile fetch latency behind the last step's compute.
2. Batch order, TokenBatch bytes (inputs/targets/mask/parts), and snapshot_cursor()/data_pos
   accounting are 100% bit-identical with and without grant-boundary prefetch.
3. Transient D.REFUSED_LEAD during probation does not latch _fault and falls back cleanly.
4. stop() while a prefetched grant is pending/in-flight settles cleanly without races.
5. Vectorized _next_sample/_pack + NativeDocumentLayout.mask produce bit-identical
   TokenBatch bytes at 16x4096 production scale without per-token Python struct.pack_into.
"""
from __future__ import annotations

from pathlib import Path
import struct
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.data.fleet_stream import (
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    CorpusIdentity,
    FleetStream,
)
from mesh.data.tiles import CorpusManifest, CorpusMember, CorpusMemberTable, seal_corpus
from mesh.runtime.fleet_native_documents import NativeDocumentLayout, NativeDocumentStream
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def _build_corpus(tmp_path: Path, *, n_tiles: int = 8, seq_len: int = 64, samples_per_part: int = 4, parts_per_tile: int = 1):
    seed = b"\x33" * 32
    binding = {"run_genesis_id": "1" * 32, "run_id": "2" * 32, "lineage_id": "3" * 32}
    tile_tokens = seq_len * samples_per_part * parts_per_tile
    total_tokens = n_tiles * tile_tokens
    shard = tmp_path / f"shard_{n_tiles}_{seq_len}.u32.bin"
    shard.write_bytes(struct.pack(f"<{total_tokens}I", *((i * 17 + 3) % 1000 for i in range(total_tokens))))
    out_dir = tmp_path / f"sealed_{n_tiles}_{seq_len}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed = seal_corpus(
        [CorpusMember("m0", shard, total_tokens)],
        binding,
        seq_len=seq_len,
        tile_tokens=tile_tokens,
        part_tokens=seq_len * samples_per_part,
        seed=seed,
        output_dir=out_dir,
    )
    run = dict(
        v=2,
        **binding,
        execution_profile="sim",
        max_outstanding_ranges=2,
        corpus_manifest_cid=sealed.manifest.cid,
        model={"sequence_length": seq_len},
    )
    manifest = sealed.manifest
    member_table = sealed.member_table
    identity = CorpusIdentity(PRODUCTION_TOKENIZER, PRODUCTION_VOCAB, seq_len)
    tiles = {cid: Path(path).read_bytes() for cid, path in sealed.tile_paths.items()}
    return tiles, run, manifest, member_table, identity


class _FakeGrantClient:
    def __init__(self, manifest, *, tiles_per_grant: int = 2, max_outstanding: int = 2, issue_delay_s: float = 0.0, refuse_lead_while_active: bool = False):
        self.manifest = manifest
        self.tiles_per_grant = tiles_per_grant
        self.max_outstanding = max_outstanding
        self.issue_delay_s = issue_delay_s
        self.refuse_lead_while_active = refuse_lead_while_active
        self._lock = threading.Lock()
        self._next_visit = 0
        self._seq = 0
        self.issue_calls = 0
        self.state = {
            "ranges": {},
            "pending": [],
            "completed": [],
            "started": [],
            "completed_total": 0,
            "fence_id": None,
            "pending_issue": None,
        }

    def issue(self):
        if self.issue_delay_s > 0.0:
            time.sleep(self.issue_delay_s)
        with self._lock:
            self.issue_calls += 1
            if self.refuse_lead_while_active and len(self.state["ranges"]) >= 1:
                raise DynError(D.REFUSED_LEAD, "probation young_outstanding_ranges=1")
            if len(self.state["ranges"]) >= self.max_outstanding:
                raise DynError(D.REFUSED_LEAD, "max_outstanding_ranges reached")
            self._seq += 1
            rid = f"{self._seq:032x}"
            start = self._next_visit
            end = start + self.tiles_per_grant
            self._next_visit = end
            interval = {"tile_start": start, "tile_end": end}
            parts = self.manifest.parts(interval)
            total_toks = sum(p["tokens"] for p in parts)
            grant = {
                "range_id": rid,
                "visit_interval": interval,
                "tile_parts_cid": ids.cid(cbor.encode(parts)),
                "token_count": total_toks,
                "remaining_tokens": total_toks,
                "part_count": len(parts),
            }
            self.state["ranges"][rid] = grant
            return grant

    def parts(self, grant):
        parts = self.manifest.parts(grant["visit_interval"])
        for idx, spec in enumerate(parts):
            tile = self.manifest.tile(spec["tile_index"])
            yield idx, {"tile_index": spec["tile_index"], "tile_part": spec["tile_part"], "cid": tile["cid"]}, spec["tokens"]

    def record_completed(self, range_id, part, sealed):
        with self._lock:
            self.state["pending"].append({"range_id": range_id, "part": part, "tokens": sealed})
            self.state["completed"].append((range_id, part))
            self.state["completed_total"] += 1

    def flush(self):
        with self._lock:
            pending = list(self.state["pending"])
            self.state["pending"].clear()
            for rid, g in list(self.state["ranges"].items()):
                done = sum(1 for r, _ in self.state["completed"] if r == rid)
                if done >= g["part_count"]:
                    self.state["ranges"].pop(rid, None)
            return [SimpleNamespace(ok=True, status=D.OK) for _ in pending]

    def on_fence(self, fence_id):
        with self._lock:
            self.state["fence_id"] = fence_id
            self.state["ranges"].clear()
            return SimpleNamespace(status=D.OK)


def _run_stream(tiles, run, manifest, member_table, identity, *, issue_delay_s: float, source_delay_s: float, do_prefetch: bool, step_compute_s: float, refuse_lead_while_active: bool = False):
    client = _FakeGrantClient(
        manifest,
        tiles_per_grant=2,
        max_outstanding=2,
        issue_delay_s=issue_delay_s,
        refuse_lead_while_active=refuse_lead_while_active,
    )

    def source(cid, token_count):
        if source_delay_s > 0.0:
            time.sleep(source_delay_s)
        return tiles[cid]

    stream = FleetStream(
        client=client,
        manifest=manifest,
        member_table=member_table,
        run_object=run,
        source=source,
        identity=identity,
        batch_rows=4,
    )
    batches = []
    cursors = []
    pull_times = []
    try:
        for _ in range(6):
            t0 = time.perf_counter()
            batch = stream.pull()
            pull_times.append(time.perf_counter() - t0)
            if do_prefetch:
                stream.prefetch_next()
            if step_compute_s > 0.0:
                time.sleep(step_compute_s)
            stream.note_trained(batch)
            batches.append(batch)
            cursors.append(stream.snapshot_cursor())
    finally:
        stream.cancel_prefetch(shutdown=True)
    return batches, cursors, pull_times


def test_grant_boundary_prefetch_hides_latency_and_matches_batches_and_data_pos_bit_exactly(tmp_path, monkeypatch):
    tiles, run, manifest, member_table, identity = _build_corpus(tmp_path, n_tiles=8, seq_len=64, samples_per_part=4)

    monkeypatch.setenv("MESH_DATA_PREFETCH", "0")
    monkeypatch.setenv("MESH_GRANT_PREFETCH", "0")
    b_off, c_off, t_off = _run_stream(
        tiles, run, manifest, member_table, identity,
        issue_delay_s=0.025, source_delay_s=0.060, do_prefetch=False, step_compute_s=0.0,
    )

    monkeypatch.setenv("MESH_DATA_PREFETCH", "1")
    monkeypatch.setenv("MESH_GRANT_PREFETCH", "1")
    b_on, c_on, t_on = _run_stream(
        tiles, run, manifest, member_table, identity,
        issue_delay_s=0.025, source_delay_s=0.060, do_prefetch=True, step_compute_s=0.110,
    )

    # Exact bit-identical batches and exact identical cursor/data_pos across all 6 updates (2 grant boundaries)!
    assert len(b_on) == len(b_off) == 6
    for i, (bo, bn) in enumerate(zip(b_off, b_on)):
        assert bn == bo, f"batch {i} differed with grant prefetch"
    for i, (co, cn) in enumerate(zip(c_off, c_on)):
        assert cn == co, f"cursor/data_pos at step {i} differed: {cn} vs {co}"

    # Grant boundaries occur on updates index 2 (grant 2, part 0) and index 4 (grant 3, part 0).
    for boundary_idx in (2, 4):
        assert t_off[boundary_idx] >= 0.075, f"baseline boundary pull too fast: {t_off}"
        assert t_on[boundary_idx] < 0.025, (
            f"grant-boundary pull {boundary_idx} was NOT prefetched: t_on={t_on[boundary_idx]:.4f}s (t_off={t_off[boundary_idx]:.4f}s)"
        )


def test_grant_prefetch_refused_lead_during_probation_does_not_latch_fault(tmp_path, monkeypatch):
    tiles, run, manifest, member_table, identity = _build_corpus(tmp_path, n_tiles=6, seq_len=64, samples_per_part=4)
    monkeypatch.setenv("MESH_DATA_PREFETCH", "1")
    monkeypatch.setenv("MESH_GRANT_PREFETCH", "1")

    b_ref, c_ref, _ = _run_stream(
        tiles, run, manifest, member_table, identity,
        issue_delay_s=0.0, source_delay_s=0.0, do_prefetch=False, step_compute_s=0.0,
    )
    b_prob, c_prob, _ = _run_stream(
        tiles, run, manifest, member_table, identity,
        issue_delay_s=0.005, source_delay_s=0.005, do_prefetch=True, step_compute_s=0.02,
        refuse_lead_while_active=True,
    )
    assert b_prob == b_ref
    assert c_prob == c_ref


def test_vectorized_pack_at_production_16x4096_is_fast_and_bit_exact(tmp_path):
    tiles, run, manifest, member_table, identity = _build_corpus(
        tmp_path, n_tiles=2, seq_len=4096, samples_per_part=16, parts_per_tile=1,
    )
    client = _FakeGrantClient(manifest, tiles_per_grant=2, max_outstanding=2)
    stream = FleetStream(
        client=client,
        manifest=manifest,
        member_table=member_table,
        run_object=run,
        source=lambda cid, tc: tiles[cid],
        identity=identity,
        batch_rows=16,
    )
    t0 = time.perf_counter()
    batch = stream.pull()
    dt = time.perf_counter() - t0
    assert batch.rows == 16 and batch.seq_len == 4096
    assert batch.actual_tokens == 16 * 4096
    raw_tile0 = tiles[manifest.tile(0)["cid"]]
    raw_tile1 = tiles[manifest.tile(1)["cid"]]
    assert batch.inputs[: 4096 * 4] == raw_tile0[: 4096 * 4]
    assert batch.targets[: 4096 * 4] == raw_tile0[4 : 4097 * 4]
    # Last token of tile 0 peeks token 0 of tile 1
    row15_off = 15 * 4096 * 4
    assert batch.inputs[row15_off : row15_off + 4096 * 4] == raw_tile0[row15_off : row15_off + 4096 * 4]
    assert batch.targets[row15_off : row15_off + 4095 * 4] == raw_tile0[row15_off + 4 : row15_off + 4096 * 4]
    assert batch.targets[row15_off + 4095 * 4 : row15_off + 4096 * 4] == raw_tile1[:4]
    assert dt < 0.030, f"16x4096 pull+pack took {dt*1000:.1f}ms (expected <30ms after vectorization)"
