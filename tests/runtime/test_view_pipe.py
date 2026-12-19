"""A fleet view larger than the pipe reaches a training process that is busy.

The supervisor hands every accepted fleet view to its training process through
a pipe.  Unchanged default: the whole frame must be taken within 0.25 s or the
rank is failed and the learner ends.  With the sealed run parameter
``legacy_trunk_home.view_handoff_budget_s`` a busy reader delays the view
instead, up to that many seconds.

Every reader here is a real child process on a real pipe.  The child sleeps,
then reads the key frame and the frames after it and prints their digests.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from mesh.node_supervisor import handoff as H
from mesh.node_supervisor.handoff import RankChannel

KEY = bytes(range(32))
FRAME_BYTES = 400_000

# argv: read fd, seconds to sleep before the first read, number of frames to read after the key.
_READER = r"""
import hashlib, json, os, sys, time
fd = int(sys.argv[1]); stall = float(sys.argv[2]); frames = int(sys.argv[3])
def exact(n):
    out = b''
    while len(out) < n:
        chunk = os.read(fd, n - len(out))
        if not chunk:
            return None
        out += chunk
    return out
def frame():
    head = exact(4)
    if head is None:
        return None
    return exact(int.from_bytes(head, 'big'))
time.sleep(stall)
key = frame()
got = []
for _ in range(frames):
    body = frame()
    if body is None:
        break
    got.append({'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest(), 'at': time.time()})
print(json.dumps({'key_ok': key == bytes(range(32)), 'frames': got}), flush=True)
"""


def _frame(tag: int, size: int = FRAME_BYTES) -> bytes:
    seed = hashlib.sha256(bytes([tag])).digest()
    return (seed * (size // len(seed) + 1))[:size]


class _Rank:
    """One real child process reading one rank's pipe."""

    def __init__(self, channel: RankChannel, rank: int, *, stall_s: float, frames: int = 1):
        attach = channel.read_fd_for(rank)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _READER, str(attach.read_fd), str(stall_s), str(frames)],
            pass_fds=(attach.read_fd,), stdout=subprocess.PIPE, text=True,
        )
        channel.started(attach)

    def result(self, timeout: float) -> dict:
        out, _ = self.proc.communicate(timeout=timeout)
        return json.loads(out)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        if self.proc.stdout is not None:
            self.proc.stdout.close()


def _select_budget(channel: RankChannel, seconds: int, lines: list[str]) -> bool:
    """Apply the sealed budget the way the supervisor does.  False where the kit cannot."""
    setter = getattr(channel, "set_view_budget", None)
    if setter is None:
        return False
    setter(seconds, log=lines.append)
    return True


def _wait_failed(channel: RankChannel, rank: int, timeout: float) -> float | None:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if rank in channel.failed_ranks():
            return time.monotonic() - start
        time.sleep(0.01)
    return None


def test_pipe_is_smaller_than_the_frame():
    r, w = os.pipe()
    try:
        H._nonblocking(w)
        taken = os.write(w, _frame(0))
    finally:
        os.close(r)
        os.close(w)
    assert taken < FRAME_BYTES


def test_default_fails_a_rank_that_does_not_read_for_longer_than_a_quarter_second():
    """Unchanged behaviour without the sealed parameter."""
    failed: list[int] = []
    channel = RankChannel(KEY, on_failed=failed.append)
    rank = _Rank(channel, 0, stall_s=3.0)
    try:
        start = time.monotonic()
        channel.send(_frame(1))
        took = time.monotonic() - start
        assert channel.failed_ranks() == (0,)
        assert failed == [0]
        assert 0.2 <= took < 1.0
    finally:
        channel.close()
        rank.stop()


def test_busy_reader_delays_the_view_and_receives_it_intact():
    failed: list[int] = []
    lines: list[str] = []
    channel = RankChannel(KEY, on_failed=failed.append)
    selected = _select_budget(channel, 30, lines)
    rank = _Rank(channel, 0, stall_s=3.0)
    frame = _frame(2)
    try:
        start = time.monotonic()
        channel.send(frame)
        held = time.monotonic() - start
        assert channel.failed_ranks() == (), (
            f"rank failed after {held:.2f} s with a reader that was busy for 3 s (sealed budget applied: {selected})")
        # The caller (the session thread that accepted the view) is not held while the reader is busy.
        assert held < 1.0
        got = rank.result(timeout=30)
        waited = time.monotonic() - start
        assert got["key_ok"] is True
        assert [f["bytes"] for f in got["frames"]] == [FRAME_BYTES]
        assert got["frames"][0]["sha256"] == hashlib.sha256(frame).hexdigest()
        assert waited >= 2.5
        assert channel.failed_ranks() == () and failed == []
        deadline = time.monotonic() + 5
        while not lines and time.monotonic() < deadline:
            time.sleep(0.01)
        delayed = [ln for ln in lines if ln.startswith("HANDOFF_VIEW_DELAYED ")]
        assert len(delayed) == 1, lines
        fields = dict(part.split("=", 1) for part in delayed[0].split()[1:])
        assert fields["rank"] == "0" and fields["bytes"] == str(FRAME_BYTES)
        assert 2.5 <= float(fields["waited_s"]) < 10.0
        assert not [ln for ln in lines if ln.startswith("HANDOFF_VIEW_FAILED ")]
    finally:
        channel.close()
        rank.stop()


def test_reader_that_never_reads_fails_at_the_bound_not_before_and_not_much_after():
    failed: list[int] = []
    lines: list[str] = []
    channel = RankChannel(KEY, on_failed=failed.append)
    selected = _select_budget(channel, 2, lines)
    rank = _Rank(channel, 0, stall_s=60.0)
    try:
        start = time.monotonic()
        channel.send(_frame(3))
        time.sleep(1.5)
        assert channel.failed_ranks() == (), f"failed before the bound (sealed budget applied: {selected})"
        after = _wait_failed(channel, 0, timeout=5.0)
        took = time.monotonic() - start
        assert after is not None, "a rank that never reads was not failed"
        assert 2.0 <= took < 3.5, took
        deadline = time.monotonic() + 2
        while failed != [0] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert failed == [0]
        gone = [ln for ln in lines if ln.startswith("HANDOFF_VIEW_FAILED ")]
        assert len(gone) == 1, lines
        fields = dict(part.split("=", 1) for part in gone[0].split()[1:])
        assert fields["rank"] == "0" and fields["bytes"] == str(FRAME_BYTES)
        assert fields["bound_s"] == "2" and 2.0 <= float(fields["waited_s"]) < 3.5
    finally:
        channel.close()
        rank.stop()


def test_one_stuck_rank_does_not_delay_the_others_and_frames_stay_in_order():
    failed: list[int] = []
    lines: list[str] = []
    channel = RankChannel(KEY, on_failed=failed.append)
    selected = _select_budget(channel, 4, lines)
    stuck = _Rank(channel, 0, stall_s=60.0)
    busy = _Rank(channel, 1, stall_s=1.5, frames=2)
    prompt = _Rank(channel, 2, stall_s=0.0, frames=2)
    first, second = _frame(4), _frame(5)
    try:
        start = time.time()
        channel.send(first)
        channel.send(second)
        assert time.time() - start < 1.0
        quick = prompt.result(timeout=20)
        slow = busy.result(timeout=20)
        want = [hashlib.sha256(first).hexdigest(), hashlib.sha256(second).hexdigest()]
        assert [f["sha256"] for f in quick["frames"]] == want, f"sealed budget applied: {selected}"
        assert [f["sha256"] for f in slow["frames"]] == want
        # The rank that reads at once has both frames long before the stuck rank's bound.
        assert quick["frames"][1]["at"] - start < 2.0
        assert slow["frames"][1]["at"] - start < 3.5
        assert _wait_failed(channel, 0, timeout=8.0) is not None
        assert channel.failed_ranks() == (0,)
        assert 4.0 <= time.time() - start < 6.0
    finally:
        channel.close()
        for rank in (stuck, busy, prompt):
            rank.stop()


def test_restarted_rank_gets_the_key_and_the_last_frame_only():
    """The module's replay rule holds with the sealed budget selected."""
    lines: list[str] = []
    channel = RankChannel(KEY)
    selected = _select_budget(channel, 5, lines)
    old = _Rank(channel, 0, stall_s=60.0)
    first, second = _frame(6), _frame(7)
    try:
        channel.send(first)
        channel.send(second)
        new = _Rank(channel, 0, stall_s=1.0, frames=2)
        try:
            # The reader asks for two frames. Closing the channel after it has had
            # time to read ends its second read, so it reports what it was sent.
            time.sleep(3.0)
            still_live = channel.failed_ranks() == ()
            channel.close()
            got = new.result(timeout=20)
        finally:
            new.stop()
        assert got["key_ok"] is True, f"sealed budget applied: {selected}"
        assert [f["sha256"] for f in got["frames"]] == [hashlib.sha256(second).hexdigest()]
        assert still_live
    finally:
        channel.close()
        old.stop()


def test_budget_is_an_integer_number_of_seconds_from_one_to_six_hundred():
    from mesh.node_supervisor.status_codes import ConfigError

    channel = RankChannel(KEY)
    try:
        for bad in (0, 601, -1, 1.5, True, "30", None):
            with pytest.raises(ConfigError):
                channel.set_view_budget(bad)
        channel.set_view_budget(1)
        channel.set_view_budget(600)
    finally:
        channel.close()


def _run_with(**home) -> dict:
    cfg = {"v": 1, "run_id": "00" * 16, "relays": ["127.0.0.1:1"]}
    cfg.update(home)
    return {"trunk_authority": "legacy_home", "legacy_trunk_home": cfg}


def test_sealed_parameter_is_validated_with_the_run_object():
    from mesh.control import trunk_authority as TA
    from mesh.wire.status import DynError

    base = TA.validate(_run_with())
    assert "view_handoff_budget_s" not in base
    assert TA.validate(_run_with(view_handoff_budget_s=30))["view_handoff_budget_s"] == 30
    for bad in (0, 601, True, "30", 30.0):
        with pytest.raises(DynError):
            TA.validate(_run_with(view_handoff_budget_s=bad))


def test_supervisor_reads_the_budget_from_the_accepted_run_object_only():
    from mesh.node_supervisor import supervisor as SUP
    from mesh.node_supervisor.status_codes import ConfigError

    read = SUP._sealed_view_handoff_budget
    assert read(None) is None
    assert read({}) is None
    assert read({"legacy_trunk_home": {"handoff_timeout_s": "60.0"}}) is None
    assert read({"legacy_trunk_home": {"view_handoff_budget_s": 45}}) == 45
    for bad in (0, 601, True, "45"):
        with pytest.raises(ConfigError):
            read({"legacy_trunk_home": {"view_handoff_budget_s": bad}})


def test_no_thread_is_started_without_the_sealed_parameter():
    before = {t.name for t in threading.enumerate()}
    channel = RankChannel(KEY)
    rank = _Rank(channel, 0, stall_s=0.0)
    try:
        channel.send(_frame(8))
        assert rank.result(timeout=20)["frames"][0]["bytes"] == FRAME_BYTES
        assert {t.name for t in threading.enumerate()} - before == set()
    finally:
        channel.close()
        rank.stop()
