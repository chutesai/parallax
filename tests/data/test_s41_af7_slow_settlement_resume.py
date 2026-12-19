"""Failing-first tests for Review A F7:
1. Slow settlement past the resume bootstrap timeout (>120s, tested via resume_settle_timeout_s)
   must NOT crash-loop on RESUME_DATA_GAP_NEGATIVE or train the mid-block from token 0 when it
   arrives in a later grant; pending resume_tok_off is preserved and applied when the block arrives.
2. Blocks already trained at or before the restored checkpoint (recorded in canon-completed-journal
   before crash, whose etcd completion was deferred via CANON_COMPLETE_DEFERRED) must be completed
   in etcd and skipped when re-granted to a new incarnation rather than re-trained.
"""
from __future__ import annotations

from collections import deque
import inspect
import json
from pathlib import Path
import threading

import pytest

from mesh.data.canon_stream import CanonFleetStream
from mesh.wire.status import DynError, DynStatus as D


def _make_stub_stream_for_bootstrap(tmp_path: Path, *, resume_cursor: dict, journal_entries: list[dict], client):
    jpath = tmp_path / "canon-completed-journal.json"
    jpath.write_text(
        json.dumps({
            "v": 1,
            "participant_id": "a" * 32,
            "run_genesis_id": "gen-af7",
            "entries": journal_entries,
        }),
        encoding="utf-8",
    )

    class _Stub(CanonFleetStream):
        def __init__(self):
            self.pid = "a" * 32
            self.inc = 2
            self.run_genesis_id = "gen-af7"
            # the grant loop reads the grant runtime settings from the sealed run object;
            # nothing is sealed here, so they are the defaults
            self.run_object = {}
            self.seq_len = 16
            self.client = client
            self._stop_ev = threading.Event()
            self._metrics_lock = threading.Lock()
            self._completed_journal_lock = threading.Lock()
            self._completed_journal_path = jpath
            self._completed_journal = self._load_completed_journal()
            self._manifest = {"revision": 1}
            self._part_queue = deque()
            self._prefetch_futures = deque()
            self._resume_cursor = dict(resume_cursor)
            self._max_resume_gap_tokens = None
            self.last_resume_data_gap = None
            self._token_pos = 0
            self._served_tokens = 4096
            self.consumed = type("_C", (), {"add": lambda self, *a, **kw: None})()
            self.grant_retries = 0
            self.persistent_grant_alarms = 0
            self._persistent_grant_alarm_s = 30.0
            self._persistent_grant_alarm_attempts = 100
            self._grant_retry_initial_backoff_s = 0.01
            self._grant_retry_max_backoff_s = 0.02
            self._resume_settle_timeout_s = 0.05
            self._pending_resume_mid = None
            self._pre_ckpt_trained_keys = set()

        def _wait_training_permitted(self):
            return True

        def _note_grant_served(self, g):
            pass

    return _Stub()


def test_af7_slow_settlement_preserves_mid_block_resume_offset(tmp_path: Path):
    sig = inspect.signature(CanonFleetStream.__init__)
    assert "resume_settle_timeout_s" in sig.parameters

    class _SlowSettleClient:
        state = {"ranges": {}, "retired_ranges": []}

        def __init__(self):
            self.calls = 0

        def issue(self):
            self.calls += 1
            # Fail while bootstrap waits out _resume_settle_timeout_s (0.05s), then return reclaimed mid-block!
            if self.calls <= 3:
                raise DynError(D.PENDING, "slow settlement")
            return {
                "range_id": "R-LATE-1",
                "issued_clock": 8192,
                "parts": [
                    (0, {"member": "fwhq_sel", "epoch": 0, "rank": 0, "block_idx": 3, "manifest_revision": 1}, 4096),
                ],
            }

        def parts(self, grant, allow_resume_started=False):
            return grant["parts"]

        def record_completed(self, rid, pidx, ptoks):
            pass

        def flush(self):
            pass

    resume_cursor = {
        "batch_seq": 10,
        "range_id": "R-OLD",
        "part_idx": 0,
        "part_tokens": 4096,
        "member": "fwhq_sel",
        "epoch": 0,
        "rank": 0,
        "block_idx": 3,
        "token_offset": 128,
        "manifest_revision": 1,
        "completed_units": [],
    }
    client = _SlowSettleClient()
    st = _make_stub_stream_for_bootstrap(tmp_path, resume_cursor=resume_cursor, journal_entries=[], client=client)

    # Must NOT raise RESUME_DATA_GAP_NEGATIVE!
    st._bootstrap_resume_and_held_ranges()
    assert len(st._part_queue) == 1
    u = st._part_queue[0]
    assert u["block_idx"] == 3
    assert u["resume_tok_off"] == 128
    assert st.last_resume_data_gap is not None
    assert st.last_resume_data_gap["tokens"] == 0

    # Also test Case B: mid-block returns in a SECOND grant (after an unrelated block in grant #1)
    class _LaterGrantClient(_SlowSettleClient):
        def issue(self):
            self.calls += 1
            if self.calls <= 3:
                raise DynError(D.PENDING, "slow settlement")
            if self.calls == 4:
                return {
                    "range_id": "R-OTHER",
                    "issued_clock": 8192,
                    "parts": [
                        (0, {"member": "owm", "epoch": 0, "rank": 0, "block_idx": 9, "manifest_revision": 1}, 4096),
                    ],
                }
            return {
                "range_id": "R-LATE-MID",
                "issued_clock": 12288,
                "parts": [
                    (0, {"member": "fwhq_sel", "epoch": 0, "rank": 0, "block_idx": 3, "manifest_revision": 1}, 4096),
                ],
            }

    client2 = _LaterGrantClient()
    st2 = _make_stub_stream_for_bootstrap(tmp_path, resume_cursor=resume_cursor, journal_entries=[], client=client2)
    st2._bootstrap_resume_and_held_ranges()
    assert st2._part_queue.popleft()["block_idx"] == 9
    assert st2._ensure_part_queue() is True
    u2 = st2._part_queue[0]
    assert u2["block_idx"] == 3
    assert u2["resume_tok_off"] == 128, "mid-block returning in a later grant must NOT train from token 0"


def test_af7_already_checkpointed_deferred_completion_skipped_on_regrant(tmp_path: Path):
    completed_recorded = []
    flushed = {"n": 0}

    class _RegrantDeferredClient:
        state = {"ranges": {}, "retired_ranges": []}

        def __init__(self):
            self.calls = 0

        def issue(self):
            self.calls += 1
            if self.calls == 1:
                # Re-grants block 2 (already trained & checkpointed at batch_seq=5, completion was deferred!)
                return {
                    "range_id": "R-REGRANT-DUP",
                    "issued_clock": 8192,
                    "parts": [
                        (0, {"member": "fwhq_sel", "epoch": 0, "rank": 0, "block_idx": 2, "manifest_revision": 1}, 4096),
                    ],
                }
            return {
                "range_id": "R-FRESH",
                "issued_clock": 12288,
                "parts": [
                    (0, {"member": "fwhq_sel", "epoch": 0, "rank": 1, "block_idx": 7, "manifest_revision": 1}, 4096),
                ],
            }

        def parts(self, grant, allow_resume_started=False):
            return grant["parts"]

        def record_completed(self, rid, pidx, ptoks):
            completed_recorded.append((rid, pidx, ptoks))

        def flush(self):
            flushed["n"] += 1

    resume_cursor = {
        "batch_seq": 5,
        "range_id": "R-OLD",
        "part_idx": 0,
        "part_tokens": 0,
        "member": None,
        "epoch": 0,
        "rank": 0,
        "block_idx": None,
        "token_offset": 0,
        "manifest_revision": 1,
        "completed_units": [["fwhq_sel", 0, 0, 2]],
    }
    journal_entries = [
        {
            "completed_at_batch_seq": 5,
            "range_id": "R-OLD",
            "part": 0,
            "tokens": 4096,
            "member": "fwhq_sel",
            "epoch": 0,
            "rank": 0,
            "block_idx": 2,
            "manifest_revision": 1,
        }
    ]
    client = _RegrantDeferredClient()
    st = _make_stub_stream_for_bootstrap(tmp_path, resume_cursor=resume_cursor, journal_entries=journal_entries, client=client)
    st._bootstrap_resume_and_held_ranges()
    # Block 2 MUST be skipped (not queued for duplicate training), completed in etcd, and fresh block 7 queued!
    assert [u["block_idx"] for u in st._part_queue] == [7]
    assert completed_recorded == [("R-REGRANT-DUP", 0, 4096)]
    assert flushed["n"] >= 1
