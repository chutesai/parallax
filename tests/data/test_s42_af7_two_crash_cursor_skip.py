"""Failing-first test for Session 42 Item 5 (A-F7 / N5 two-crash cursor-only skip):

Reproduces the exact N5 two-crash scenario:
- Timeline 1: checkpoint 1 at batch_seq=100 after block A (idx=10).
  Then trains X (idx=11) at seq=103 with etcd completion deferred,
  Y (idx=12) at seq=105 (completed in etcd),
  Z (idx=13) at seq=107 (completed in etcd). Crash #1.
- Timeline 2 (restores ckpt 1): queues Y (replay), Z (replay), X (re-granted real).
  Trains Y -> checkpoint 2 lands at batch_seq=105 (containing A and Y, NOT Z or X). Crash #2.
- Timeline 3 (restores ckpt 2):
  - X MUST NOT be skipped even though dead-timeline journal had X@103 <= 105!
  - Y MUST NOT be replayed or trained twice!
  - Z MUST be replayed once!
  - Final queue has Z and X (and neither A nor Y): zero blocks skipped, zero trained twice.
- Also verifies: if a block IS in the restored checkpoint's cursor (completed_units), a re-grant
  from a deferred completion IS skipped and completed in etcd without duplicate training.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading

from mesh.data.canon_stream import CanonFleetStream


def _make_stub_stream(tmp_path: Path, *, inc: int, resume_cursor: dict, client, jpath: Path):
    class _Stub(CanonFleetStream):
        def __init__(self):
            self.pid = "a" * 32
            self.inc = inc
            self.run_genesis_id = "gen-s42-af7"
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
            self._cursor_completed_units = [
                [str(x[0]), int(x[1]), int(x[2]), int(x[3])]
                for x in (resume_cursor.get("completed_units") or [])
            ]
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


def test_af7_two_crash_sequence_never_skips_untrained_x_and_never_retrains_y(tmp_path: Path):
    jpath = tmp_path / "canon-completed-journal.json"
    # Timeline 1 wrote A@100, X@103 (completion deferred in etcd), Y@105, Z@107 to journal before Crash #1
    jpath.write_text(
        json.dumps({
            "v": 1,
            "participant_id": "a" * 32,
            "run_genesis_id": "gen-s42-af7",
            "entries": [
                {"completed_at_batch_seq": 100, "range_id": "R0", "part": 0, "tokens": 4096, "member": "fwhq_sel", "epoch": 0, "rank": 0, "block_idx": 10, "manifest_revision": 1},
                {"completed_at_batch_seq": 103, "range_id": "R1", "part": 0, "tokens": 4096, "member": "fwhq_sel", "epoch": 0, "rank": 1, "block_idx": 11, "manifest_revision": 1},
                {"completed_at_batch_seq": 105, "range_id": "R2", "part": 0, "tokens": 4096, "member": "fwhq_sel", "epoch": 0, "rank": 2, "block_idx": 12, "manifest_revision": 1},
                {"completed_at_batch_seq": 107, "range_id": "R3", "part": 0, "tokens": 4096, "member": "fwhq_sel", "epoch": 0, "rank": 3, "block_idx": 13, "manifest_revision": 1},
            ],
        }),
        encoding="utf-8",
    )

    class _RegrantXClient:
        state = {"ranges": {}, "retired_ranges": []}

        def __init__(self, range_id: str):
            self.range_id = range_id
            self.issued = 0
            self.completed_calls = []

        def issue(self):
            self.issued += 1
            if self.issued == 1:
                # Re-grants uncommitted block X (rank=1, block_idx=11)
                return {
                    "range_id": self.range_id,
                    "issued_clock": 16384,
                    "parts": [
                        (0, {"member": "fwhq_sel", "epoch": 0, "rank": 1, "block_idx": 11, "manifest_revision": 1}, 4096),
                    ],
                }
            return {
                "range_id": f"{self.range_id}-NEXT",
                "issued_clock": 20480,
                "parts": [
                    (0, {"member": "fwhq_sel", "epoch": 0, "rank": 4, "block_idx": 14, "manifest_revision": 1}, 4096),
                ],
            }

        def parts(self, grant, allow_resume_started=False):
            return grant["parts"]

        def record_completed(self, rid, pidx, ptoks):
            self.completed_calls.append((rid, pidx, ptoks))

        def flush(self):
            pass

    # Timeline 2: restore ckpt1 at batch_seq=100 (contains ONLY block A=10)
    ckpt1_cursor = {
        "v": 2,
        "batch_seq": 100,
        "range_id": "R0",
        "part_idx": 0,
        "part_tokens": 0,
        "member": None,
        "epoch": 0,
        "rank": 0,
        "block_idx": None,
        "token_offset": 0,
        "manifest_revision": 1,
        "completed_units": [["fwhq_sel", 0, 0, 10]],
    }
    c2 = _RegrantXClient("R-INC2-X")
    st2 = _make_stub_stream(tmp_path, inc=2, resume_cursor=ckpt1_cursor, client=c2, jpath=jpath)
    st2._bootstrap_resume_and_held_ranges()
    q2 = [(u["block_idx"], u["is_replay_only"]) for u in st2._part_queue]
    assert q2 == [(12, True), (13, True), (11, False)], f"inc=2 queue mismatch: {q2}"
    assert c2.completed_calls == [], "inc=2 must not skip any untrained block"

    # Timeline 2 trains Y (block 12) and checkpoints at batch_seq=105 BEFORE training Z (13) or X (11).
    # Then CRASH #2!
    ckpt2_cursor = {
        "v": 2,
        "batch_seq": 105,
        "range_id": "R2",
        "part_idx": 0,
        "part_tokens": 0,
        "member": None,
        "epoch": 0,
        "rank": 0,
        "block_idx": None,
        "token_offset": 0,
        "manifest_revision": 1,
        "completed_units": [["fwhq_sel", 0, 0, 10], ["fwhq_sel", 0, 2, 12]],
    }

    # Timeline 3: restore ckpt2 at batch_seq=105 (contains A=10 and Y=12; does NOT contain Z=13 or X=11!)
    c3 = _RegrantXClient("R-INC3-X")
    st3 = _make_stub_stream(tmp_path, inc=3, resume_cursor=ckpt2_cursor, client=c3, jpath=jpath)
    st3._bootstrap_resume_and_held_ranges()
    q3 = [(u["block_idx"], u["is_replay_only"]) for u in st3._part_queue]
    # Z (13, replay) and X (11, real) MUST BOTH be queued; A (10) and Y (12) MUST NOT be retrained!
    assert q3 == [(13, True), (11, False)], (
        f"N5 two-crash bug: expected [(13, True), (11, False)], got {q3} (completed_calls={c3.completed_calls})"
    )
    assert c3.completed_calls == [], f"X was wrongly completed/skipped without training: {c3.completed_calls}"


def test_af7_cursor_completed_block_is_skipped_when_regranted_after_deferred_completion(tmp_path: Path):
    """When block A (10) IS in the checkpointed cursor's completed_units (completion deferred before ckpt),
    re-granting A skips duplicate training and completes it in etcd, while untrained X (11) trains normally."""
    jpath = tmp_path / "canon-completed-journal.json"
    jpath.write_text(
        json.dumps({"v": 1, "participant_id": "a" * 32, "run_genesis_id": "gen-s42-af7", "entries": []}),
        encoding="utf-8",
    )

    class _RegrantAClient:
        state = {"ranges": {}, "retired_ranges": []}

        def __init__(self):
            self.completed_calls = []
            self.flushes = 0

        def issue(self):
            return {
                "range_id": "R-REGRANT-AX",
                "issued_clock": 8192,
                "parts": [
                    (0, {"member": "fwhq_sel", "epoch": 0, "rank": 0, "block_idx": 10, "manifest_revision": 1}, 4096),
                    (1, {"member": "fwhq_sel", "epoch": 0, "rank": 1, "block_idx": 11, "manifest_revision": 1}, 4096),
                ],
            }

        def parts(self, grant, allow_resume_started=False):
            return grant["parts"]

        def record_completed(self, rid, pidx, ptoks):
            self.completed_calls.append((rid, pidx, ptoks))

        def flush(self):
            self.flushes += 1

    ckpt_cursor = {
        "v": 2,
        "batch_seq": 100,
        "range_id": "R0",
        "part_idx": 0,
        "part_tokens": 0,
        "member": None,
        "epoch": 0,
        "rank": 0,
        "block_idx": None,
        "token_offset": 0,
        "manifest_revision": 1,
        "completed_units": [["fwhq_sel", 0, 0, 10]],
    }
    client = _RegrantAClient()
    st = _make_stub_stream(tmp_path, inc=2, resume_cursor=ckpt_cursor, client=client, jpath=jpath)
    st._bootstrap_resume_and_held_ranges()
    assert [u["block_idx"] for u in st._part_queue] == [11]
    assert client.completed_calls == [("R-REGRANT-AX", 0, 4096)]
    assert client.flushes >= 1
