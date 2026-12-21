"""A replay of a long journal tail makes the version steps the journal records and no other.

The slot worker is the real one, in this process, built as in test_expert_owner_host_checkpoint.py (no
relay, no control store, ``checkpoint_every_folds=0`` and ``checkpoint_every_s=0``: the worker writes no
checkpoint of its own, so every fold stays in the journal tail).  "A" holds the slot at term 1 and folds
twelve versions of one expert; "B" takes the slot at term 2 and replays the twelve.

Before: the kit counts an expert's age in the worker's steps and walks its recovery ladder for an
expert long without a fold: a first attempt at once, and a minute of wall clock later a version of the
expert's own (a repair keyframe).  A replay advanced the step every 0.3 s of a replayed fold (at launch
shape a replayed fold takes seconds: about 27 steps a fold, and a tail of twelve takes minutes), so an
expert that was idle got such a step DURING the replay, beside the steps the journal records: 'journal
replay diverged at entry N (keyframe): version 2 != recorded v1', or a replay that stalled behind those
steps, or a new holder that stood ahead of its journal without saying so.

Here a fold takes milliseconds, so both clocks of launch shape are given by hand while "B" replays: 27
steps and 8.1 s of the kit's wall clock (27 x 0.3 s) for every turn of the replay's loop.  Nothing else
is stood in for: the journal, the kit and the replay are the tree's own.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from mesh.model import federated_relora_resilience as RES
from mesh.runtime import expert_owner_host as EOH
from mesh.runtime.async_expert_state import ExpertStateKey
from tests.runtime import test_expert_owner_host_checkpoint as CKPT

SLOT, EXPERT, FOLDS = CKPT.SLOT, CKPT.WIRE_EXPERT, 12
STEPS_A_FOLD = 27


def _close(*workers) -> None:
    for w in workers:
        if w is None:
            continue
        try:
            w.controller.close()
        except Exception:  # noqa: BLE001
            pass
        w.journal.close()


class _KitClock:
    """The wall clock as the kit's recovery ladder reads it: the real one, plus what the test adds."""

    def __init__(self) -> None:
        self.ahead_s = 0.0

    def time(self) -> float:
        return time.time() + self.ahead_s

    def __getattr__(self, name):
        return getattr(time, name)


def _slot(w) -> dict[tuple[int, int], tuple[int, str]]:
    return {(layer, int(x)): (int(w._state(layer, x).base_version), str(w._state(layer, x).checksum))
            for layer in range(w.shape["layers"]) for x in w.owned}


def test_a_long_journal_tail_replays_to_exactly_the_recorded_versions(tmp_path: Path, monkeypatch):
    a = b = None
    try:
        a = CKPT._worker(tmp_path, monkeypatch, term=1)
        assert not a._checkpoints_on()               # no checkpoint between the folds: a tail of twelve
        assert EXPERT in [int(x) for x in a.owned] and len(a.owned) > 1
        a.replay_journal()
        a.journal.open_for_append()
        checksums = {0: a._state(0, EXPERT).checksum}
        for v in range(FOLDS):
            CKPT._round([a], v, checksums)
        slot_dir = tmp_path / "state" / f"slot_{SLOT:04d}"
        entries = EOH.FoldJournal.read_slot(slot_dir)
        assert len(entries) == FOLDS and not any(x.get("rekey") for x in entries), entries
        assert not list(slot_dir.glob("*ckpt*")) and not list(slot_dir.glob("*checkpoint*")), sorted(slot_dir.iterdir())
        want = _slot(a)
        assert want[(0, EXPERT)][0] == FOLDS
        assert all(v == 0 for (k, (v, _c)) in want.items() if k != (0, EXPERT)), want
        a.journal.close()

        b = CKPT._worker(tmp_path, monkeypatch, term=2)
        drive = b._drive
        clock = _KitClock()
        idle_keys = [k for k in want if k != (0, EXPERT)]

        def slow_fold_drive(*args, **kw):
            b.step += STEPS_A_FOLD
            clock.ahead_s += STEPS_A_FOLD * 0.3
            out = drive(*args, **kw)
            moved = {k: int(b._state(k[0], k[1], checksum=False).base_version) for k in idle_keys}
            moved = {f"moe{k[0]}.expert{k[1]}": v for k, v in moved.items() if v != want[k][0]}
            assert not moved, ("the replay made version steps the journal does not record (idle experts, "
                               f"recorded at v0, after {b.replayed_folds} replayed folds, step {b.step}): {moved}")
            return out

        monkeypatch.setattr(RES, "time", clock)
        b._drive = slow_fold_drive
        try:
            b.replay_journal()
        finally:
            b._drive = drive
            monkeypatch.setattr(RES, "time", time)
        assert clock.ahead_s > 90.0                  # more than the ladder's minute passed for the kit
        got = _slot(b)
        assert b.step > 250
        assert not b.restored                        # nothing but the journal built this slot
        assert got == want, ("the replay made version steps the journal does not record: "
                             f"{ {k: (want[k][0], got[k][0]) for k in want if want[k] != got[k]} }")
        assert b.replayed_folds == FOLDS

        # And if the kit does give an expert a version of its own during a replay, the replay says so
        # instead of handing on a slot that is ahead of its journal.
        if not hasattr(b, "_verify_replayed_versions"):
            pytest.fail("a replay does not compare the slot with its journal at the end")
        recorded = {(0, EXPERT): FOLDS}
        b._verify_replayed_versions(recorded)        # the truth, as the replay itself has just checked it
        idle = next(int(x) for x in b.owned if int(x) != EXPERT)
        b._orig_encode_keyframe(b._local_key(ExpertStateKey(0, idle)).wire_key, reason="test")
        b.step += 1
        drive()
        assert int(b._state(0, idle).base_version) == 1
        with pytest.raises(RuntimeError, match="does not record") as err:
            b._verify_replayed_versions(recorded)
        assert f"moe0.expert{idle} v1 (journal: v0)" in str(err.value), str(err.value)
        with pytest.raises(RuntimeError, match="does not record"):
            b._verify_replayed_versions({(0, EXPERT): FOLDS - 1, (0, idle): 1})
        b._verify_replayed_versions({(0, EXPERT): FOLDS, (0, idle): 1})
    finally:
        _close(a, b)
