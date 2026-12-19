"""Failing-first tests for Session 42 Item 1 (A-F4 authority persistence + served_tokens):

1. Across real encode_canon_sched_rows -> prune_canon_sched -> decode_canon_sched_rows
   round trips after every step:
   - A block reported corrupt by learner X is NEVER re-granted to X (0 of 6).
   - That block IS granted to another learner Y from reclaim_queue.
   - After the configured distinct reports (threshold=2), the block is quarantined and
     never granted again.
2. Against real etcd + DataAuthority:
   - Same persistence round-trip invariants hold through DataAuthority.issue / report_corrupt_block.
   - Re-granting a corrupt/reclaimed block does NOT inflate authority counters['served']
     while preserving exact conservation served == completed + abandoned + outstanding.
3. On CanonFleetStream:
   - Tokens of a corrupt, untrained block NEVER advance stream.served_tokens.
"""
from __future__ import annotations

from collections import deque
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mesh.data.canon_authority_state import (
    allocate_canon_range,
    decode_canon_sched_rows,
    encode_canon_sched_rows,
    record_corrupt_report,
)
from mesh.data.canon_stream import (
    CanonBlockContentCorruptionError,
    CanonFleetStream,
    _FetchedBlock,
)
from tests.data.test_canon_exact_resume import _setup_cluster
from tests.data.test_s41_af4_corrupt_block_n8 import _make_sched


def _roundtrip_sched(sched: dict) -> dict:
    """Real persistence round-trip: encode -> prune_canon_sched -> decode."""
    main_raw, chunk_puts, _ = encode_canon_sched_rows(sched, prev_chunks=0)
    reloaded, _ = decode_canon_sched_rows(main_raw, lambda k: chunk_puts.get(k))
    return reloaded


def test_af4_persistence_roundtrip_excludes_reporter_grants_peer_and_quarantines(tmp_path):
    ms, sched = _make_sched(tmp_path)
    pid_x = "1" * 32
    pid_y = "2" * 32
    pid_z = "3" * 32

    sched = _roundtrip_sched(sched)

    # Grant 0 to learner X (1 block)
    sched, iv0, _, _ = allocate_canon_range(
        sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_x,
        target_tokens=4096, max_range_tokens=16384, max_part_tokens=16384,
        max_parts=1, lead_tokens=16384, blocks_per_grant=1, now_ms=1000,
    )
    sched = _roundtrip_sched(sched)
    bad_blk = iv0["block_indices"][0]

    # Learner X reports bad_blk corrupt -> persisted via prune/encode/decode
    sched, q_now, ukey = record_corrupt_report(
        sched, {"visit_interval": iv0}, 0, reporter_pid=pid_x,
        reason="sha256_mismatch", threshold=2, now_ms=2000, min_report_interval_ms=0,
    )
    assert q_now is False
    sched = _roundtrip_sched(sched)
    assert len(sched["reclaim_queue"]) == 1
    assert pid_x in (sched["reclaim_queue"][0].get("excluded_pids") or []), (
        "prune_canon_sched dropped excluded_pids on persistence round-trip"
    )

    # 6 rounds for learner X with real persistence round-trips after each step -> 0 of 6 may return bad_blk
    for round_i in range(6):
        sched, iv_next, _, _ = allocate_canon_range(
            sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_x,
            target_tokens=4096, max_range_tokens=16384, max_part_tokens=16384,
            max_parts=1, lead_tokens=16384, blocks_per_grant=1,
            now_ms=3000 + round_i * 1000,
        )
        sched = _roundtrip_sched(sched)
        assert bad_blk not in iv_next["block_indices"], (
            f"reporter X was re-granted corrupt block {bad_blk} on round {round_i + 1} after persistence round-trip"
        )

    # Learner Y requests a grant -> MUST receive bad_blk from reclaim_queue
    sched, iv_y, _, _ = allocate_canon_range(
        sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_y,
        target_tokens=4096, max_range_tokens=16384, max_part_tokens=16384,
        max_parts=1, lead_tokens=16384, blocks_per_grant=1, now_ms=10000,
    )
    sched = _roundtrip_sched(sched)
    assert iv_y["block_indices"] == [bad_blk]

    # Learner Y reports it too and the trusted side's own check finds the block damaged ->
    # QUARANTINED and purged from reclaim_queue (learner reports alone never quarantine).
    sched, q_now2, ukey2 = record_corrupt_report(
        sched, {"visit_interval": iv_y}, 0, reporter_pid=pid_y,
        reason="sha256_mismatch", threshold=2, now_ms=11000, min_report_interval_ms=0,
        trusted_verify=lambda _member, _block_idx: "corrupt",
    )
    assert q_now2 is True
    assert ukey2 == ukey
    sched = _roundtrip_sched(sched)
    assert len(sched["reclaim_queue"]) == 0
    assert any(q["block_idx"] == bad_blk for q in sched["quarantined"])

    # Neither X, Y, nor Z ever receives bad_blk again
    for idx, pid in enumerate((pid_x, pid_y, pid_z)):
        sched, iv_after, _, _ = allocate_canon_range(
            sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid,
            target_tokens=4096, max_range_tokens=16384, max_part_tokens=16384,
            max_parts=1, lead_tokens=16384, blocks_per_grant=1,
            now_ms=12000 + idx * 1000,
        )
        sched = _roundtrip_sched(sched)
        assert bad_blk not in iv_after["block_indices"]


def test_af4_real_etcd_authority_corrupt_exclusion_and_no_reclaim_served_inflation(tmp_path):
    from mesh.data.trainer import TrainerDataClient
    from tests.data.test_canon_dataserve import _LocalDataAuthorityTransport

    env = _setup_cluster(tmp_path, blocks_per_grant=1, n_blocks=20)
    try:
        auth = env["auth"]
        auth_ref = [auth]
        pid_x, pid_y = env["pids"][0], env["pids"][1]
        now_ms = [int(time.time() * 1000)]
        auth.clock = lambda: now_ms[0]

        cx = TrainerDataClient(
            pid_x, 1, auth.ro, auth.manifest, _LocalDataAuthorityTransport(auth_ref, pid_x, 1),
            lookup_range=lambda rid: auth.lookup_range(rid),
            state_path=tmp_path / "cx.cbor",
        )
        cy = TrainerDataClient(
            pid_y, 1, auth.ro, auth.manifest, _LocalDataAuthorityTransport(auth_ref, pid_y, 1),
            lookup_range=lambda rid: auth.lookup_range(rid),
            state_path=tmp_path / "cy.cbor",
        )

        # 1. Grant 0 to X (1 block)
        g0 = cx.issue()
        rid0 = g0["range_id"]
        bad_blk = g0["visit_interval"]["block_indices"][0]
        bad_tok = int(g0["token_count"])
        served_after_first = auth.audit()["served"]
        assert served_after_first == bad_tok

        # The authority's own check of its corpus copy cannot decide for X's report (as on a
        # host without the block) and finds the block damaged when Y reports it.
        trusted = [None]
        auth.manifest.verify_block_trusted = lambda _member, _block_idx: trusted[0]

        # 2. X reports bad_blk corrupt
        now_ms[0] += 15_000
        assert cx.report_corrupt(rid0, 0, reason="sha256_mismatch").ok

        # 3. X requests 4 more grants -> NEVER re-granted bad_blk, each gets a fresh block
        for i in range(4):
            now_ms[0] += 15_000
            gi = cx.issue()
            assert bad_blk not in gi["visit_interval"]["block_indices"], (
                f"real etcd DataAuthority re-granted corrupt block {bad_blk} to reporter X on attempt {i + 1}"
            )
            # Complete the healthy part so X frees its active range slot
            cx.record_completed(gi["range_id"], 0, int(gi["token_count"]))
            cx.flush()

        served_before_y = auth.audit()["served"]

        # 4. Y requests a grant -> receives bad_blk from reclaim_queue WITHOUT inflating served!
        now_ms[0] += 15_000
        gy = cy.issue()
        assert gy["visit_interval"]["block_indices"] == [bad_blk]
        c_after_y_issue = auth.audit()
        assert c_after_y_issue["served"] == served_before_y, (
            f"re-granting reclaimed corrupt block inflated authority served: {served_before_y} -> {c_after_y_issue['served']}"
        )

        # 5. Y reports it and the trusted check confirms -> quarantined, conservation holds, served unchanged
        trusted[0] = "corrupt"
        now_ms[0] += 15_000
        assert cy.report_corrupt(gy["range_id"], 0, reason="sha256_mismatch").ok
        c_final = auth.audit()
        assert c_final["served"] == served_before_y
        assert c_final["served"] == c_final["completed"] + c_final["abandoned"] + c_final["outstanding"]
        st = auth.canon_status()
        assert any(q["block_idx"] == bad_blk for q in st["quarantined"])
    finally:
        env["elec"][1].keeper.stop(revoke=True)
        env["srv"].server_close()
        env["table"].close()


def test_af4_corrupt_untrained_block_never_advances_stream_served_tokens():
    """A grant whose block is corrupt and untrained must NOT advance stream.served_tokens."""
    corrupt_reported = []

    class _StubClient:
        def parts(self, grant, *, allow_resume_started=False):
            return [
                (
                    0,
                    {
                        "member": "fwhq_sel",
                        "epoch": 0,
                        "rank": grant["rank"],
                        "block_idx": grant["block_idx"],
                        "manifest_revision": 1,
                    },
                    4096,
                )
            ]

        def report_corrupt(self, rid, part, reason=""):
            corrupt_reported.append((rid, part, reason))

    class _StubStream:
        pid = "a" * 32
        inc = 1
        batch_rows = 2
        seq_len = 16
        corrupt_reports = 0
        outage_retries = 0
        persistent_http_alarms = 0
        unreachable_alarms = 0
        _metrics_lock = threading.Lock()
        _stop_ev = threading.Event()
        _abandon_refused_sealed = False   # outage.refused_completion_abandon_s not sealed (the stream's constructor sets it)
        _persistent_http_alarm_s = 30.0
        _persistent_http_alarm_attempts = 5
        _unreachable_alarm_s = 60.0
        _http_retry_initial_backoff_s = 0.01
        _http_retry_max_backoff_s = 0.05
        _pending_resume_mid = None
        _pre_ckpt_trained_keys = set()
        _resume_cursor = None
        _cur_block = None
        _cur_tok_off = 0
        _batch_seq = 0
        _token_pos = 0
        _served_tokens = 0
        _manifest = {"revision": 1}
        identity = SimpleNamespace(tokenizer="gpt2", vocab=50257)
        client = _StubClient()

        def __init__(self):
            self._part_queue = deque()
            self._prefetch_futures = deque()

        @property
        def served_tokens(self) -> int:
            return CanonFleetStream.served_tokens.fget(self)

        def _cursor_is_past_unit(self, ukey):
            return CanonFleetStream._cursor_is_past_unit(self, ukey)

        def _note_grant_served(self, grant):
            CanonFleetStream._note_grant_served(self, grant)

        def _note_served_clock(self, clk: int):
            CanonFleetStream._note_served_clock(self, clk)

        def _ensure_part_queue(self):
            return bool(self._part_queue)

        def _maybe_submit_prefetch(self):
            pass

        def _fetch_and_verify_block(self, unit):
            if unit["block_idx"] == 0:
                raise CanonBlockContentCorruptionError("sha256 mismatch on corrupt block 0")
            toks = np.arange(1, 34, dtype="<u4")
            return _FetchedBlock(
                range_id=unit["range_id"], part_idx=0, part_tokens=33, member="fwhq_sel",
                plan_domain="web", epoch=0, rank=unit["rank"], block_idx=unit["block_idx"],
                tokens=toks, doc_boundaries=[33], fetch_s=0.001, wire_bytes=128,
                url_used="https://127.0.0.1:9600", manifest_revision=1,
            )

    stub = _StubStream()
    # Enqueue a grant containing ONLY corrupt block 0 with issued_clock=4096
    CanonFleetStream._enqueue_grant_parts(
        stub, {"range_id": "R_BAD", "issued_clock": 4096, "rank": 0, "block_idx": 0}
    )
    # Before verifying/training anything, served_tokens MUST NOT advance for unverified block
    res_bad = CanonFleetStream._next_verified_block(stub)
    assert res_bad is None
    assert len(corrupt_reported) == 1
    assert stub.served_tokens == 0, (
        f"corrupt untrained block advanced stream.served_tokens to {stub.served_tokens} (expected 0)"
    )

    # Enqueue a healthy grant with issued_clock=8192 -> verifying it DOES advance served_tokens
    CanonFleetStream._enqueue_grant_parts(
        stub, {"range_id": "R_GOOD", "issued_clock": 8192, "rank": 1, "block_idx": 1}
    )
    res_good = CanonFleetStream._next_verified_block(stub)
    assert res_good is not None
    assert stub.served_tokens == 8192
