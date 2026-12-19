"""Failing-first tests for Review A F4 (N8 single-reporter corrupt block loop + mid-batch corrupt tail deadlock):
1. A block reported corrupt by reporter A must NOT be re-granted back to reporter A (0 of 6 loops).
   Reporter A gets fresh healthy work immediately, while reporter B receives the reclaimed block and
   triggers 2-reporter quarantine.
2. If the final block of a grant is corrupt while a batch is half-packed and the node can hold only
   one outstanding range (REFUSED_LEAD on second issue), the stream flushes the partial batch instead
   of deadlocking trying to issue a second grant mid-batch.
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from mesh.data.canon_authority_state import (
    CanonManifestStore,
    allocate_canon_range,
    init_canon_sched,
    record_corrupt_report,
)
from mesh.data import canon_stream
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_stream import CanonBlockContentCorruptionError, CanonFleetStream, _FetchedBlock
from mesh.data.canon_trust import build_run_canon_policy, sign_canon_manifest
from mesh.wire import envelope
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_dataserve import _make_val_artifact, _write_synthetic_member


def _make_sched(tmp_path):
    import hashlib
    canon_root = tmp_path / "canon"
    canon_root.mkdir()
    cidx_dir = tmp_path / "cidx"
    val_dir = tmp_path / "val"
    _write_synthetic_member(canon_root, "fwhq_sel", n_blocks=20, tokens_per_block=4096, seed_offset=5)
    vc = _make_val_artifact(val_dir, "val_mix_s1", n_windows=2, seq_len=16)
    control_seed = hashlib.sha256(b"af4-ctrl").digest()
    control_pub = envelope.pubkey_of_seed(control_seed)
    binding = {
        "run_id": hashlib.sha256(b"af4-run").hexdigest()[:32],
        "run_genesis_id": hashlib.sha256(b"af4-gen").hexdigest()[:32],
        "lineage_id": hashlib.sha256(b"af4-lin").hexdigest()[:32],
    }
    manifest = build_stage_manifest(
        canon_root,
        stage="S1",
        target_stage_tokens=20 * 4096,
        val_contracts={"val_mix_s1": vc},
        seal_block_merkle=True,
        merkle_cache_dir=cidx_dir,
        allow_planned_late_reservation=False,
    )
    signed = sign_canon_manifest(manifest, binding=binding, seed=control_seed)
    ro = dict(binding)
    ro["canon_policy"] = build_run_canon_policy(signed_manifest_env=signed, manifest=manifest)
    ms = CanonManifestStore(
        signed, control_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir,
    )
    sched = init_canon_sched(ms.manifest, binding["run_genesis_id"])
    return ms, sched


def test_af4_corrupt_block_never_regranted_to_same_reporter_and_quarantined_by_peer(tmp_path):
    ms, sched = _make_sched(tmp_path)
    pid_a = "a" * 32
    pid_b = "b" * 32

    # Grant 1 to pid_a (1 block)
    sched, iv0, _parts0, _tok0 = allocate_canon_range(
        sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_a, target_tokens=4096, max_range_tokens=16384,
        max_part_tokens=16384, max_parts=1, lead_tokens=16384, blocks_per_grant=1, now_ms=1000,
    )
    bad_blk = iv0["block_indices"][0]
    grant0 = {"visit_interval": iv0}

    # pid_a reports bad_blk corrupt -> below 2-reporter threshold -> goes to reclaim_queue
    sched, q_now, ukey = record_corrupt_report(
        sched, grant0, 0, reporter_pid=pid_a, reason="sha256_mismatch",
        threshold=2, now_ms=2000, min_report_interval_ms=0,
    )
    assert not q_now
    assert len(sched["reclaim_queue"]) == 1

    # Exact Review A probe: 6 rounds of allocate_canon_range for pid_a -> MUST NEVER get bad_blk again!
    for round_i in range(6):
        sched, iv_next, _, _ = allocate_canon_range(
            sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_a, target_tokens=4096, max_range_tokens=16384,
            max_part_tokens=16384, max_parts=1, lead_tokens=16384, blocks_per_grant=1,
            now_ms=3000 + round_i * 1000,
        )
        assert bad_blk not in iv_next["block_indices"], (
            f"F4/N8 loop: reporter pid_a was re-granted its own reported corrupt block {bad_blk} on round {round_i + 1}"
        )

    # Now peer pid_b asks for a grant -> MUST receive bad_blk from reclaim_queue for independent verification
    sched, iv_b, _, _ = allocate_canon_range(
        sched, ms, run_genesis_id=ms.body["run_genesis_id"], pid=pid_b, target_tokens=4096, max_range_tokens=16384,
        max_part_tokens=16384, max_parts=1, lead_tokens=16384, blocks_per_grant=1,
        now_ms=10000,
    )
    assert iv_b["block_indices"] == [bad_blk]

    # pid_b reports it too and the trusted side's own check finds the block damaged ->
    # QUARANTINED and purged from reclaim_queue (learner reports alone never quarantine).
    sched, q_now2, ukey2 = record_corrupt_report(
        sched, {"visit_interval": iv_b}, 0, reporter_pid=pid_b, reason="sha256_mismatch",
        threshold=2, now_ms=11000, min_report_interval_ms=0,
        trusted_verify=lambda _member, _block_idx: "corrupt",
    )
    assert q_now2 is True
    assert ukey2 == ukey
    assert len(sched["reclaim_queue"]) == 0
    assert any(q["block_idx"] == bad_blk for q in sched["quarantined"])


def test_af4_half_packed_batch_with_corrupt_tail_flushes_without_mid_batch_issue():
    """If the last queued unit of batch_range_id is corrupt, _pack_one_batch must NOT call client.issue() mid-batch."""
    issue_called = {"n": 0}
    corrupt_reported = []

    class _StubClient:
        def report_corrupt(self, rid, part, reason=""):
            corrupt_reported.append((rid, part, reason))

    class _StubStream:
        pid = "a" * 32
        inc = 1
        batch_rows = 4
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
        _cur_block = None
        _cur_tok_off = 0
        _batch_seq = 0
        _token_pos = 0
        _served_tokens = 32
        _manifest = {"revision": 1}
        identity = SimpleNamespace(tokenizer="gpt2", vocab=50257)
        client = _StubClient()

        def __init__(self):
            # Grant R1 has 2 units: part 0 (32 tokens = 2 rows), part 1 (corrupt!)
            self._part_queue = deque([
                {"range_id": "R1", "part": 0, "member": "fwhq_sel", "domain": "web", "epoch": 0, "rank": 0, "block_idx": 0, "manifest_revision": 1},
                {"range_id": "R1", "part": 1, "member": "fwhq_sel", "domain": "web", "epoch": 0, "rank": 1, "block_idx": 1, "manifest_revision": 1},
            ])
            self._prefetch_futures = deque()

        def _ensure_part_queue(self):
            if self._part_queue:
                return True
            issue_called["n"] += 1
            raise DynError(D.REFUSED_LEAD, "young node limited to 1 outstanding range")

        def _maybe_submit_prefetch(self):
            pass

        def _fetch_and_verify_block(self, unit):
            if unit["block_idx"] == 0:
                # 33 tokens -> 2 full rows of 16 tokens
                toks = np.arange(1, 34, dtype="<u4")
                return _FetchedBlock(
                    range_id="R1", part_idx=0, part_tokens=33, member="fwhq_sel", plan_domain="web",
                    epoch=0, rank=0, block_idx=0, tokens=toks, doc_boundaries=[33],
                    fetch_s=0.001, wire_bytes=128, url_used="https://127.0.0.1:9600",
                    manifest_revision=1,
                )
            raise CanonBlockContentCorruptionError("sha256 mismatch on tail block")

    stub = _StubStream()
    stub._next_verified_block = lambda required_range_id=None: CanonFleetStream._next_verified_block(
        stub, required_range_id=required_range_id
    )
    batch = CanonFleetStream._pack_one_batch(stub)
    assert batch is not None
    assert issue_called["n"] == 0, "must NOT call client.issue() mid-batch when tail block is corrupt"
    assert len(corrupt_reported) == 1
    assert corrupt_reported[0][:2] == ("R1", 1)
    assert batch.batch.rows == 2  # flushed partial batch of 2 rows!
