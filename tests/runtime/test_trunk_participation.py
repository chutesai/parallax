"""Scheduling privileges must not turn failed work into fleet-wide waiting."""
from mesh.runtime.trunk_syncer.participation import Participation


def observe(state, version, timely):
    return state.observe(version, timely=timely, misses_to_suspend=3, successes_to_resume=2)


def test_probation_hysteresis_and_recovery():
    s = Participation()
    assert not s.eligible
    assert not observe(s, 1, True)
    assert observe(s, 2, True) and s.eligible
    assert not observe(s, 3, False) and s.eligible
    assert not observe(s, 4, False) and s.eligible
    assert observe(s, 5, False) and not s.eligible
    assert not observe(s, 6, True)
    assert observe(s, 7, True) and s.eligible


def test_duplicate_commit_cannot_qualify_and_incarnation_revokes():
    s = Participation()
    observe(s, 1, True)
    observe(s, 1, True)
    assert not s.eligible and s.successes == 1
    observe(s, 2, True)
    s.revoke()
    assert not s.eligible
    observe(s, 3, True)
    assert not s.eligible
    observe(s, 4, True)
    assert s.eligible


def test_intermittent_recovery_does_not_flap_privileges():
    s = Participation()
    for v in range(1, 20):
        observe(s, v, v % 2 == 1)
    assert not s.eligible
