"""Failing-first tests for Deliverable 5: eliminate duplicate production same-tile
fetches and overlap next-row tile fetch on a background thread with identical
batches, data order, and data_pos accounting."""
from __future__ import annotations

import struct
import time
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.data.fleet_stream import CorpusIdentity, FleetStream, PRODUCTION_SEQ_LEN
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def _build_synthetic_stream(
    *,
    n_tiles: int = 2,
    samples_per_tile: int = 4,
    seq_len: int = PRODUCTION_SEQ_LEN,
    execution_profile: str = "production",
    source_delay_s: float = 0.0,
    fail_calls: set[int] | None = None,
):
    tile_tokens = samples_per_tile * seq_len
    tiles_bytes = {}
    tiles_meta = []
    for t_idx in range(n_tiles):
        toks = [(t_idx * tile_tokens + i) % 1000 + 1 for i in range(tile_tokens)]
        raw = struct.pack("<" + "I" * tile_tokens, *toks)
        cid = ids.cid(raw)
        tiles_bytes[cid] = raw
        tiles_meta.append(
            {
                "tile_index": t_idx,
                "cid": cid,
                "token_count": tile_tokens,
                "part_count": 1,
                "part_tokens": [tile_tokens],
            }
        )

    parts_all = [
        {
            "tile_index": t_idx,
            "tile_part": 0,
            "tokens": tile_tokens,
            "cid": tiles_meta[t_idx]["cid"],
        }
        for t_idx in range(n_tiles)
    ]
    grant = {
        "range_id": "aa" * 16,
        "visit_interval": {"tile_start": 0, "tile_end": n_tiles},
        "tile_parts_cid": ids.cid(cbor.encode(parts_all)),
        "token_count": n_tiles * tile_tokens,
        "remaining_tokens": n_tiles * tile_tokens,
        "part_count": len(parts_all),
    }

    class _FakeManifest:
        body = {"tiles": tiles_meta}

        def tile(self, visit: int):
            return tiles_meta[visit % len(tiles_meta)]

        def parts(self, interval):
            return parts_all

    class _FakeMemberTable:
        body = {
            "members": [
                {"tile_start": 0, "tile_end": n_tiles, "member_cid": ids.cid(b"m0")}
            ]
        }

        def bind(self, manifest, run_object, *, seq_len):
            return None

    class _FakeClient:
        def __init__(self):
            self.state = {
                "ranges": {grant["range_id"]: grant},
                "pending": [],
                "completed": [],
                "started": [],
                "completed_total": 0,
                "fence_id": None,
            }

        def issue(self):
            return grant

        def parts(self, g):
            for idx, p in enumerate(parts_all):
                yield idx, p, p["tokens"]

        def record_completed(self, range_id, part, sealed):
            self.state["completed_total"] += 1

        def flush(self):
            return []

        def on_fence(self, fence_id):
            self.state["fence_id"] = fence_id
            return SimpleNamespace(ok=True, status=D.OK)

    source_calls = []

    def source(cid, token_count):
        call_no = len(source_calls) + 1
        source_calls.append((call_no, cid, token_count))
        if source_delay_s > 0.0:
            time.sleep(source_delay_s)
        if fail_calls and call_no in fail_calls:
            raise DynError(D.RETRY_UNAVAILABLE, "injected transient source failure")
        return tiles_bytes[cid]

    identity = CorpusIdentity.production() if seq_len == PRODUCTION_SEQ_LEN else CorpusIdentity("o200k-d1", 201_216, seq_len)
    stream = FleetStream(
        client=_FakeClient(),
        manifest=_FakeManifest(),
        member_table=_FakeMemberTable(),
        run_object={"execution_profile": execution_profile},
        source=source,
        identity=identity,
        batch_rows=1,
    )
    return stream, source_calls, tiles_bytes


def test_production_same_tile_tail_does_not_refetch_tile_twice():
    stream, source_calls, _ = _build_synthetic_stream(
        n_tiles=1, samples_per_tile=3, execution_profile="production"
    )
    batch = stream.pull()
    assert batch is not None
    assert batch.rows == 1
    assert batch.actual_tokens == PRODUCTION_SEQ_LEN
    assert len(source_calls) == 1, (
        f"expected 1 relay source() fetch for a same-tile sample, got {len(source_calls)}"
    )
    stream.note_trained(batch)


def test_background_prefetch_matches_batches_and_cursor_and_overlaps_compute():
    # Baseline: no prefetch
    base_stream, _, _ = _build_synthetic_stream(
        n_tiles=2, samples_per_tile=4, execution_profile="production", source_delay_s=0.04
    )
    # Prefetch arm
    pref_stream, _, _ = _build_synthetic_stream(
        n_tiles=2, samples_per_tile=4, execution_profile="production", source_delay_s=0.04
    )
    assert hasattr(pref_stream, "prefetch_next"), "FleetStream must expose prefetch_next()"

    base_pull_times = []
    pref_pull_times = []
    for step_idx in range(6):
        t0 = time.perf_counter()
        b_base = base_stream.pull()
        base_pull_times.append(time.perf_counter() - t0)
        time.sleep(0.05)  # simulated compute
        base_stream.note_trained(b_base)

        t1 = time.perf_counter()
        b_pref = pref_stream.pull()
        pref_pull_times.append(time.perf_counter() - t1)
        pref_stream.prefetch_next()
        time.sleep(0.05)  # simulated compute overlapping next row fetch
        pref_stream.note_trained(b_pref)

        assert b_pref.batch_id == b_base.batch_id
        assert b_pref.inputs == b_base.inputs
        assert b_pref.targets == b_base.targets
        assert b_pref.mask == b_base.mask
        assert b_pref.actual_tokens == b_base.actual_tokens
        assert b_pref.parts == b_base.parts
        assert pref_stream.snapshot_cursor() == base_stream.snapshot_cursor()

    # Steady-state same-tile steps (steps 1, 2, 3) should overlap the 40ms fetch with 50ms compute
    steady_base = sorted(base_pull_times[1:4])[1]
    steady_pref = sorted(pref_pull_times[1:4])[1]
    assert steady_base >= 0.035, f"baseline pull unexpectedly fast: {steady_base}"
    assert steady_pref < 0.020, f"prefetch did not overlap compute: base={steady_base:.4f}s pref={steady_pref:.4f}s"

    pref_stream.stop("11" * 16, reason="drain")


def test_prefetch_transient_error_does_not_latch_and_stop_cleans_up():
    # Call 1 = step 0 sync fetch (ok), call 2 = background prefetch (fails), call 3 = step 1 sync fallback (ok)
    stream, source_calls, _ = _build_synthetic_stream(
        n_tiles=1, samples_per_tile=3, execution_profile="production",
        source_delay_s=0.01, fail_calls={2},
    )
    b0 = stream.pull()
    stream.prefetch_next()
    time.sleep(0.03)  # let background prefetch encounter injected error
    assert stream._fault is None, "background prefetch failure must NOT latch stream._fault"
    stream.note_trained(b0)

    b1 = stream.pull()
    assert b1 is not None and b1.batch_id == 2
    assert len(source_calls) == 3
    stream.note_trained(b1)
    stream.stop("22" * 16, reason="cancel")
