"""A simulator learner whose session is reopened with another composer id
must sign and send its expert evidence under the new id.

Found by the launch-shape run at 5d65a70aa: a late joiner's first pull of
twenty 5.9 MB versions took 128 s, its session lapsed and was reopened with a
new composer id, and all 96 of its later deliveries were refused by the relay
as naming an id that is not the signer's.
"""
from __future__ import annotations

import collections
import types

from mesh.sim import kit_expert_learner as KEL


class _Client:
    def __init__(self) -> None:
        self.composer_base = 20001


class _Kel:
    def __init__(self) -> None:
        self.cid = 20001
        self.pid = "ab" * 32
        self.routed = {(0, 0)}
        self.first_sync = {"done": True}
        self.stats = {"sync_bytes": 0}
        self.sent_as: list[int] = []

    def sync(self, keys=None):
        return 0

    def contribute(self, keys):
        self.sent_as.append(int(self.cid))
        return 1


def test_evidence_is_sent_under_the_session_current_composer_id():
    kel = _Kel()
    client = _Client()
    learner = types.SimpleNamespace(
        _kit_expert=kel,
        _kit_expert_out=None,
        _learner_client=client,
        telemetry=types.SimpleNamespace(
            expert_folds_installed=0, expert_folds_verified=0, expert_evidence_sent=0,
            refusals_by_status=collections.Counter(),
        ),
    )
    KEL.exercise(learner, 1)
    client.composer_base = 20777  # the session was reopened and leased another id
    KEL.exercise(learner, 2)
    assert kel.sent_as == [20001, 20777]


def test_a_session_reopened_during_a_long_pull_does_not_cost_the_round():
    """The pull of a cold join can outlast the session (60 s lease, no heartbeat while pulling).
    The round's evidence must be made under the composer id the session holds after the pull.
    Before: the id was read once, before the pull, and the relay refused the whole round
    (32 to 33 rows per 64-learner run, 644 at 256 learners)."""
    kel = _Kel()
    client = _Client()

    def slow_pull(keys=None):
        client.composer_base = 20888      # the session lapsed and was reopened while pulling
        return 0

    kel.sync = slow_pull
    kel.composer_id_changes = []
    learner = types.SimpleNamespace(
        _kit_expert=kel, _kit_expert_out=None, _learner_client=client,
        telemetry=types.SimpleNamespace(
            expert_folds_installed=0, expert_folds_verified=0, expert_evidence_sent=0,
            refusals_by_status=collections.Counter(),
        ),
    )
    KEL.exercise(learner, 1)
    assert kel.sent_as == [20888]
    assert [(c["from"], c["to"]) for c in kel.composer_id_changes] == [(20001, 20888)]


def test_after_a_long_pull_the_learner_heartbeats_before_it_makes_evidence(monkeypatch):
    """Launch-shape run at 6f49a0741: both learners whose pull outlasted the session (99 s)
    still lost one round (80 rows), because the learner learns of the reopened session only at
    its next heartbeat, which came after the round."""
    kel = _Kel()
    client = _Client()
    clock = [1000.0]
    monkeypatch.setattr(KEL.time, "monotonic", lambda: clock[0])

    def slow_pull(keys=None):
        clock[0] += 99.0
        return 0

    def heartbeat(force=False):
        client.composer_base = 20999      # the reopened session's id becomes known here

    kel.sync = slow_pull
    kel.composer_id_changes = []
    kel.longest_pull_s = 0.0
    learner = types.SimpleNamespace(
        _kit_expert=kel, _kit_expert_out=None, _learner_client=client, _maybe_heartbeat=heartbeat,
        telemetry=types.SimpleNamespace(
            expert_folds_installed=0, expert_folds_verified=0, expert_evidence_sent=0,
            refusals_by_status=collections.Counter(),
        ),
    )
    KEL.exercise(learner, 1)
    assert kel.sent_as == [20999] and kel.longest_pull_s == 99.0
