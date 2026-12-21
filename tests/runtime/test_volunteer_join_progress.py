"""The first join shows its progress to the person at the machine: bytes done of the total, percent,
rate, time left, at most one line per 15 s, and a completion line.

The Spark restore already counts the bytes and prints a JSON event into the rank's log
(``checkpoint_restore_progress``); nobody at the terminal saw it, and it carries no time left.  The
real reader's own progress function prints the events here; the real rank log reader with the
supervisor's hooks turns them into the plain lines and the status page's ``join`` entry."""
from __future__ import annotations

import contextlib
import io
import os
import threading
import time

from mesh.backends.spark_gb10.checkpoint import RestoreReader
from mesh.node_supervisor import phase_says, volunteer_says as says
from mesh.node_supervisor.rank_log import RankLog
from mesh.node_supervisor.supervisor import _State, _note_learner_health


def _wait(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _real_events(total: int, steps: int) -> list[str]:
    """The lines the real restore reader prints while ``steps`` chunks of a ``total``-byte join arrive."""
    reader = RestoreReader.__new__(RestoreReader)
    reader.lock = threading.Lock()
    reader._bytes_done, reader._bytes_total = 0, total
    reader._progress_interval_s, reader._last_progress = 0.0001, 0.0
    reader._started_s = time.monotonic() - 100.0          # the restore has been running for 100 s
    reader._phase = "load"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for _ in range(steps):
            time.sleep(0.001)
            reader._maybe_progress(total // (2 * steps))
    return out.getvalue().splitlines()


def test_restore_events_become_progress_lines_with_time_left_and_a_completion_line(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_says, "JOIN_PROGRESS_EVERY_S", 0.0)
    out: list[str] = []
    state = _State()
    log = RankLog(tmp_path / "rank0.log", lambda: (), on_health=lambda body: _note_learner_health(state, 0, body),
                  **phase_says.rank_log_hooks(state, 0, out.append))
    events = _real_events(total=56_000_000_000, steps=4)
    assert len(events) == 4 and '"checkpoint_restore_progress"' in events[0]
    for line in events:
        os.write(log.write_fd, (line + "\n").encode())
    os.write(log.write_fd, b'{"bytes_done": 56000000000, "bytes_total": 56000000000, "elapsed_s": 900.0, '
                           b'"event": "checkpoint_restore_progress", "pct": 100.0, "phase": "complete", "rate_mib_s": 59.3}\n')
    assert _wait(lambda: any("first join complete" in line for line in out)), out
    log.close()
    progress = [line for line in out if line.startswith("LEARNER: first join, ")]
    assert len(progress) == 4, out
    assert "7.0 GB of 56.0 GB (12.5%)" in progress[0] and "/s, about " in progress[0] and " left" in progress[0]
    assert "28.0 GB of 56.0 GB (50.0%)" in progress[-1]
    done = [line for line in out if "first join complete" in line]
    assert len(done) == 1 and "56.0 GB in 15 min 00 s" in done[0]
    join = state.snapshot()["learner_ops"]["0"]["join"]
    assert join["done"] is True and join["bytes_total"] == 56_000_000_000 and join["percent"] == 100.0


def test_progress_lines_are_at_most_one_per_interval(tmp_path):
    out: list[str] = []
    state = _State()
    hooks = phase_says.rank_log_hooks(state, 0, out.append)
    for line in _real_events(total=1_000_000_000, steps=50):
        import json
        hooks["on_progress"](json.loads(line))
    assert len([x for x in out if x.startswith("LEARNER: first join, ")]) == 1      # 50 events within a second
    assert state.snapshot()["learner_ops"]["0"]["join"]["done"] is False


def test_the_progress_object_for_a_stage_with_no_known_total():
    lines: list[str] = []
    clock = [0.0]
    p = says.Progress("downloading the model", every_s=15.0, clock=lambda: clock[0], out=lines.append)
    for _ in range(40):
        clock[0] += 1.0
        p.add(10_000_000)
    assert len(lines) == 3 and "so far at 10.0 MB/s (total size not known yet)" in lines[0]
    p.update(p.done_bytes, total=800_000_000)
    clock[0] += 15.0
    p.add(10_000_000)
    assert "of 800.0 MB (51.2%)" in lines[-1] and "left" in lines[-1]
    p.finish()
    assert "done, 410.0 MB in 55 s" in lines[-1]
