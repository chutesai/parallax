"""The supervisor's status endpoint shows the learner's trunk health.

The supervisor already reads every line its training process prints (it writes the rank log). It now
keeps the last ``LEARNER_HEALTH {...}`` line and its status snapshot carries it as ``learner_health``.
A training process that prints no such line leaves the status body as it was.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from mesh.node_supervisor import rank_log, supervisor


def _pump(tmp_path: Path, lines: list[str]) -> tuple[list[dict], str]:
    seen: list[dict] = []
    path = tmp_path / "rank0.log"
    try:
        log = rank_log.RankLog(path, lambda: (), on_health=seen.append)
    except TypeError:                  # the code before the fix has no such hook
        log = rank_log.RankLog(path, lambda: ())
    os.write(log.write_fd, ("\n".join(lines) + "\n").encode())
    log.release_parent()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and (not path.exists() or path.read_text().count("\n") < len(lines)):
        time.sleep(0.02)
    log.close()
    return seen, path.read_text()


def test_the_last_health_line_reaches_the_status_snapshot(tmp_path):
    stalled = {"trunk": {"state": "trunk_stalled", "pause": True, "steps_since_record": 26}}
    lines = ['NATIVE_TRAIN_STEP {"step": 1}', 'LEARNER_HEALTH ' + json.dumps({"trunk": {"state": "ok"}}),
             "noise LEARNER_HEALTH not at the start of a line", 'LEARNER_HEALTH ' + json.dumps(stalled),
             "LEARNER_HEALTH {not json"]
    seen, text = _pump(tmp_path, lines)
    assert text.splitlines() == lines                     # the log itself is untouched
    assert seen == [{"trunk": {"state": "ok"}}, stalled]
    state = supervisor._State()
    assert "learner_health" not in state.snapshot()
    supervisor._note_learner_health(state, 0, seen[-1])
    assert state.snapshot()["learner_health"] == {"0": stalled}


def test_a_rank_that_prints_no_health_line_changes_nothing(tmp_path):
    seen, text = _pump(tmp_path, ['NATIVE_TRAIN_STEP {"step": 1}'])
    assert seen == [] and text == 'NATIVE_TRAIN_STEP {"step": 1}\n'
    assert "learner_health" not in supervisor._State().snapshot()
