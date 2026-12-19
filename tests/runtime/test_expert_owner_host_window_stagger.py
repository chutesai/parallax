"""The first releases of a slot's experts can be spread over a sealed time.

Measured need: with 180 s between an expert's folds and nothing else, 256 learners' first rows
closed every expert's window in the same minute, and every later fold of every expert fell into
the same minute too (55, 0, 45, 76 folds in four consecutive minutes; no learner had anything
folded in the second).  ``MESH_EVL_OWNER_HOST_WINDOW_STAGGER_S`` makes an expert's first release
wait for its hash's share of that time.
"""
from __future__ import annotations

import pytest

from mesh.runtime import expert_owner_host_queue as Q


def _drive(policy: Q.WindowPolicy, *, experts: int = 160, seconds: int = 720) -> list[int]:
    """Every expert always has a full window of rows waiting; returns releases per minute."""
    clock = [0.0]
    q = Q.ExpertWindowQueue(policy, now=lambda: clock[0])
    keys = [f"moe{e % 20}.expert{e // 20}" for e in range(experts)]
    seq = 0
    per_minute = [0] * (seconds // 60)
    last: dict[str, float] = {}
    for t in range(seconds):
        clock[0] = float(t)
        for wk in keys:                      # top the queue up: 32 senders, a newer row each second
            seq += 1
            for sender in range(32):
                q.put(wk, sender=sender, base_version=0, sequence=seq, ident=f"{wk}/{sender}/{seq}", item=(wk, sender))
        for wk in q.due():
            rows = q.take(wk)
            if rows:
                assert len(rows) <= policy.max_rows
                if wk in last:
                    assert t - last[wk] >= policy.min_interval_s     # the minimum interval holds with the stagger
                last[wk] = float(t)
                per_minute[t // 60] += 1
    return per_minute


def test_without_the_stagger_every_expert_folds_in_the_same_minute():
    per_minute = _drive(Q.WindowPolicy(window_s=60.0, rows=32, min_interval_s=180.0, max_rows=32))
    assert per_minute[0] == 160 and per_minute[1] == 0 and per_minute[2] == 0 and per_minute[3] == 160


def test_with_the_stagger_sealed_to_the_minimum_interval_every_minute_has_its_share_of_folds():
    per_minute = _drive(Q.WindowPolicy(window_s=60.0, rows=32, min_interval_s=180.0, max_rows=32, stagger_s=180.0))
    # 160 experts, one fold each per 180 s: about 53 a minute, every minute, from the first
    assert sum(per_minute[:3]) == 160
    for n in per_minute:
        assert 35 <= n <= 72, per_minute


def test_the_sealed_value_is_read_and_checked():
    base = {Q.SEALED_WINDOW_S: "60", Q.SEALED_WINDOW_MIN_INTERVAL_S: "180"}
    assert Q.sealed_window_policy(base, contributor_cap=32).stagger_s == 0.0
    assert Q.sealed_window_policy(dict(base, **{Q.SEALED_WINDOW_STAGGER_S: "180"}), contributor_cap=32).stagger_s == 180.0
    with pytest.raises(ValueError):
        Q.sealed_window_policy(dict(base, **{Q.SEALED_WINDOW_STAGGER_S: "-1"}), contributor_cap=32)
    with pytest.raises(ValueError):
        Q.sealed_window_policy({Q.SEALED_WINDOW_STAGGER_S: "180"}, contributor_cap=32)      # without a window
    assert Q.sealed_window_policy({}, contributor_cap=32) is None
    shares = [Q.first_release_share(f"moe{i}.expert0") for i in range(200)]
    assert min(shares) >= 0.0 and max(shares) < 1.0 and len({round(x, 3) for x in shares}) > 150
