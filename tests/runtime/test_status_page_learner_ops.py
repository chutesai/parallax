"""The supervisor's status page shows what the rank says about itself (``learner_ops``), and the
rank's plain lines reach the person at the terminal.

The rank prints ``LEARNER_OPS {"<section>": {...}}`` (offers, checkpointing, join, holding) and
``LEARNER: ...`` lines into its log.  The real ``RankLog`` reader hands the first to the status body
(one entry per rank and section, with the time it was printed) and the second to the supervisor's own
log, also when a line arrives split across two reads; ``LEARNER_HEALTH`` is handled as before."""
from __future__ import annotations

import json
import os
import time

from mesh.node_supervisor import phase_says
from mesh.node_supervisor.rank_log import RankLog
from mesh.node_supervisor.supervisor import _State, _note_learner_health


def _wait(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_rank_lines_reach_the_status_page_and_the_supervisor_log(tmp_path):
    state = _State()
    forwarded: list[str] = []
    log = RankLog(tmp_path / "rank0.log", lambda: (), on_health=lambda body: _note_learner_health(state, 0, body),
                  **phase_says.rank_log_hooks(state, 0, forwarded.append))
    fd = log.write_fd
    os.write(fd, b'NATIVE_TRAIN_STEP {"step": 1}\nLEARNER_HEALTH {"trunk": {"state": "ok"}}\n')
    os.write(fd, b'LEARNER_OPS {"offers": {"merged": 3, "refused": 2, "last_merge_age_s": 12.5}}\n')
    os.write(fd, b'LEARNER: holding: the fleet cannot be reac')          # a line split across two writes
    time.sleep(0.2)
    os.write(fd, b'hed since 12:00\nLEARNER_OPS {"checkpointing": {"on": false, "reason": "low_disk_space"}}\n')
    os.write(fd, b'not LEARNER: a line that only contains the token\nLEARNER_OPS not json\n')
    assert _wait(lambda: "checkpointing" in (state.snapshot().get("learner_ops") or {}).get("0", {}))
    log.close()
    snap = state.snapshot()
    ops = snap["learner_ops"]["0"]
    assert ops["offers"] == {"merged": 3, "refused": 2, "last_merge_age_s": 12.5}
    assert ops["checkpointing"] == {"on": False, "reason": "low_disk_space"}
    assert set(ops["_at"]) == {"offers", "checkpointing"} and abs(ops["_at"]["offers"] - time.time()) < 30
    assert snap["learner_health"]["0"] == {"trunk": {"state": "ok"}}          # as before
    assert forwarded == ["LEARNER: holding: the fleet cannot be reached since 12:00"]
    text = (tmp_path / "rank0.log").read_text()
    assert "LEARNER_OPS" in text and "LEARNER: holding" in text               # the rank log keeps every line


def test_without_the_hooks_the_reader_is_as_before(tmp_path):
    seen = []
    log = RankLog(tmp_path / "rank0.log", lambda: (), on_health=seen.append)
    os.write(log.write_fd, b'LEARNER_HEALTH {"a": 1}\nLEARNER_OPS {"offers": {}}\nLEARNER: x\n')
    assert _wait(lambda: seen == [{"a": 1}])
    log.close()
