"""A validator process that is inside a long replay still says which learner it follows.

Run c3 (real processes, a loaded host, an unpublished measurement): the processes that followed
learners judged chained units (three continuations ended at a cheat's mismatch), and NONE of those verdicts
reached a home. Each process says which learner it follows in a file the others read, and a file older than
300 s is taken as a dead process; the file was written once a pass over the requests, and a pass that replays
a continuation's steps takes longer than that on a loaded host. The others then judged the learner's units
themselves ("not followed by this validator") and began to follow it too.

The file is now touched while the process lives. Before the change:
an unpublished measurement.
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path


class _Backend:
    def __init__(self, node):
        self.node, self.ended = node, []

    def chain_node(self):
        return self.node

    def end_chain(self, why):
        self.ended.append(why)
        self.node = None


class _Validator:
    def __init__(self, node):
        self.backend = _Backend(node)


def _as_pid(monkeypatch, pid: int) -> None:
    from mesh.guards import spot_validator as V

    monkeypatch.setattr(V.os, "getpid", lambda: pid)


def test_a_process_in_a_long_pass_is_still_seen_to_follow_its_learner(tmp_path: Path, monkeypatch) -> None:
    from mesh.guards import spot_validator as V

    monkeypatch.setattr(V, "ADVERT_BEAT_S", 0.05, raising=False)
    busy, free = _Validator(7), _Validator(None)
    _as_pid(monkeypatch, 1000)
    assert V._followed_elsewhere(tmp_path, busy) == set()
    advert = tmp_path / "chains" / "1000.json"
    old = time.time() - 1000.0
    os.utime(advert, (old, old))                    # its pass over the requests began 1,000 s ago and has not ended
    time.sleep(0.6)
    _as_pid(monkeypatch, 1001)
    assert V._followed_elsewhere(tmp_path, free) == {7}
    assert free.backend.ended == [] and busy.backend.ended == []


def test_a_process_that_is_gone_is_not(tmp_path: Path, monkeypatch) -> None:
    from mesh.guards import spot_validator as V

    monkeypatch.setattr(V, "ADVERT_BEAT_S", 0.05, raising=False)
    gone, free = _Validator(7), _Validator(None)
    _as_pid(monkeypatch, 1000)
    V._followed_elsewhere(tmp_path, gone)
    del gone
    gc.collect()
    time.sleep(0.4)                                 # (its touching ends with the validator)
    advert = tmp_path / "chains" / "1000.json"
    old = time.time() - 1000.0
    os.utime(advert, (old, old))
    time.sleep(0.4)
    _as_pid(monkeypatch, 1001)
    assert V._followed_elsewhere(tmp_path, free) == set()
