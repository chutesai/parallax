"""How long the simulated learner waits before asking again to complete a grant part.

It retried a refused Complete after 0.25, 0.5 and 0.75 s, also when the refusal was REFUSED_DEADLINE or
UNKNOWN_COMMIT, which a shard leader returns when its commit queue is over its deadline. Measured in rung
70e1be726_m1_n512: for two minutes after the shard leader kill all three shard leaders refused about 400
completions a minute with REFUSED_DEADLINE and the two windows fell to 83 and 84 percent: refused work came
straight back. Under the sealed grant retry rule the wait is the rule's backoff (1 to 2 s, 2 to 4 s, 4 to 8 s);
without it the old waits.
"""
import random

from mesh.participant import grant_retry as GR
from mesh.participant.backends.synthetic import learner as L


def test_rule_gives_the_issue_backoff_bounds_for_completions():
    rng = random.Random(7)
    for attempt, (lo, hi) in ((1, (1.0, 2.0)), (2, (2.0, 4.0)), (3, (4.0, 8.0))):
        waits = [GR.complete_retry_delay(rng, attempt) for _ in range(200)]
        assert lo <= min(waits) and max(waits) <= hi and max(waits) - min(waits) > 0.3 * (hi - lo)
    assert GR.complete_retry_delay(random.Random(1), 0) >= 1.0


def _learner(sealed):
    ln = object.__new__(L.SyntheticLearner)
    ln._grant_policy = object() if sealed else None
    ln._grant_complete_rng = random.Random(3)
    return ln


def test_sealed_learner_waits_the_rule_backoff_between_completion_attempts():
    ln = _learner(True)
    waits = [ln._complete_backoff_s(a) for a in (0, 1, 2)]
    assert 1.0 <= waits[0] <= 2.0 and 2.0 <= waits[1] <= 4.0 and 4.0 <= waits[2] <= 8.0


def test_unsealed_learner_keeps_the_old_waits():
    ln = _learner(False)
    assert [ln._complete_backoff_s(a) for a in (0, 1, 2, 3)] == [0.25, 0.5, 0.75, 1.0]


def test_both_completion_retry_sites_use_it():
    import inspect

    src = inspect.getsource(L.SyntheticLearner)
    assert src.count("self._sleep(self._complete_backoff_s(attempt))") == 2
    assert "self._sleep(0.25 * (attempt + 1))" not in src
