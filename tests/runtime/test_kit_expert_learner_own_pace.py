"""The simulated learner's expert rounds on a thread of their own (a simulator setting).

At 256 learners (an unpublished measurement) a learner made about five expert
rounds in six minutes: a round was started once per twelve steps of the synthetic learner's loop,
and that loop spends its time on trunk offers and polls.  The share of learners that delivered
anything in a minute fell from 0.98 to 0.09 while the owners had capacity and the pulls were fast.
"""
from __future__ import annotations

import collections
import threading
import time
import types

from mesh.sim import kit_expert_learner as KEL


class _Kel:
    def __init__(self) -> None:
        self.cid = 20001
        self.pid = "ab" * 32
        self.routed = {(0, 0)}
        self.first_sync = {"done": True}
        self.stats = {"sync_bytes": 0}
        self.rounds = 0

    def sync(self, keys=None):
        return 0

    def contribute(self, keys):
        self.rounds += 1
        return 1


def _learner(kel):
    return types.SimpleNamespace(
        _kit_expert=kel, _kit_expert_out=None, _learner_client=types.SimpleNamespace(composer_base=20001),
        stop_event=threading.Event(),
        telemetry=types.SimpleNamespace(expert_folds_installed=0, expert_folds_verified=0, expert_evidence_sent=0,
                                        refusals_by_status=collections.Counter()),
    )


def test_with_the_setting_rounds_do_not_wait_for_the_learners_loop(monkeypatch):
    monkeypatch.setenv("MESH_SIM_KIT_EXPERT_OWN_PACE_S", "0.1")
    kel = _Kel()
    learner = _learner(kel)
    try:
        KEL.exercise(learner, 12)          # the loop calls once, then is busy elsewhere for a long time
        time.sleep(1.0)
        assert kel.rounds >= 5
        KEL.exercise(learner, 24)          # a later call starts no second thread
        assert sum(t.name == "kit-expert-rounds" for t in threading.enumerate()) == 1
    finally:
        learner.stop_event.set()


def test_without_it_a_round_is_made_per_call_as_before(monkeypatch):
    monkeypatch.delenv("MESH_SIM_KIT_EXPERT_OWN_PACE_S", raising=False)
    kel = _Kel()
    learner = _learner(kel)
    KEL.exercise(learner, 12)
    time.sleep(0.3)
    assert kel.rounds == 1 and not hasattr(learner, "_kit_expert_thread")
